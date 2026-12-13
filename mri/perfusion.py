"""ASL signal ratios and the DSC pre-bolus signal check."""

import csv
import io
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pydicom
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import SimpleITK as sitk

from common import Project, parser, save_rows, xyz


def comparisons(project, locations):
    brain = xyz(project.grid) > 0
    with np.load(project.cavity / "cavity_t1_adc.npz") as masks:
        fluid = np.zeros_like(brain)
        for visit in project.followup:
            fluid |= masks[visit]
    distance = ndi.distance_transform_edt(~fluid)
    inside = ndi.distance_transform_edt(brain) > 3
    x = np.arange(len(brain))[:, None, None]
    left = inside & (x < project.reference_stop)
    baseline = []
    for sequence in ("flair", "t1c", "adc"):
        a = project.array(project.config["baseline"], sequence)
        if sequence == "flair":
            weight = ndi.gaussian_filter(brain.astype("float32"), 1)
            a[brain] = ndi.gaussian_filter(a * brain, 1)[brain] / weight[brain]
        baseline.append(a / np.median(a[left]))

    def features(points):
        index = tuple(points.T)
        return np.column_stack([points / 15, *(a[index] / 0.1 for a in baseline), distance[index] / 10])

    fixed = project.sites()
    outside = ~project.exclusion(inside)
    outside[tuple(np.concatenate(list(fixed.values())).T)] = False
    start = project.config["perfusion"]["pool_start"]
    pool = inside & (x > start) & (distance > 5) & (ndi.distance_transform_edt(outside) > 5)
    for site in project.site_names:
        target = locations[site + "_matched_target"]
        reference = locations[site + "_matched_ref"]
        interior = target[distance[tuple(target.T)] > 5]
        off_site = np.ones_like(brain)
        off_site[tuple(fixed[site].T)] = False
        local = np.argwhere(pool & (ndi.distance_transform_edt(off_site) <= 20))
        score, nearest = cKDTree(features(local)).query(features(interior))
        keep = score <= 2
        yield (
            site,
            interior,
            reference[distance[tuple(target.T)] > 5],
            interior[keep],
            local[nearest[keep]],
        )


def stacks(archive, series, out, baseline=None):
    frames = {}
    for member in series["members"]:
        data = archive.read(archive.infolist()[member])
        ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
        if ds.PhotometricInterpretation != "MONOCHROME2":
            continue
        time = int(ds.TemporalPositionIdentifier) if baseline is not None else 0
        normal = np.cross(*np.asarray(ds.ImageOrientationPatient, float).reshape(2, 3))
        frames.setdefault(time, []).append((normal @ np.asarray(ds.ImagePositionPatient, float), data))
    times = sorted(frames)
    if baseline is not None:
        first, stop = baseline
        if not 0 <= first < stop <= len(times):
            raise ValueError("Incomplete DSC baseline")
        times = times[first:stop]
    for time in times:
        slices = sorted(frames[time], key=lambda item: item[0])
        spacing = np.diff([z for z, _ in slices])
        if len(slices) != series["unique_z"] or min(spacing) < 0.01 or np.ptp(spacing) > 0.1:
            raise ValueError("Incomplete or irregular perfusion stack")
        with TemporaryDirectory(dir=out) as tmp:
            files = []
            for i, (_, data) in enumerate(slices):
                path = Path(tmp) / f"{i}.dcm"
                path.write_bytes(data)
                files.append(str(path))
            image = sitk.ReadImage(files, sitk.sitkFloat32)
        yield image


def centers(grid, image, tx, points):
    mask = np.zeros(grid.GetSize(), dtype="uint8")
    mask[tuple(points.T)] = 1
    labels = sitk.GetImageFromArray(mask.T)
    labels.CopyInformation(grid)
    return xyz(sitk.Resample(labels, image, tx.GetInverse(), sitk.sitkNearestNeighbor)) > 0


def asl(grid, image, tx, pairs):
    data = xyz(image)

    def sample(points):
        indices = [
            image.TransformPhysicalPointToContinuousIndex(
                tx.TransformPoint(grid.TransformIndexToPhysicalPoint(p))
            )
            for p in points.tolist()
        ]
        return ndi.map_coordinates(data, np.asarray(indices).T, order=1, cval=np.nan)

    def ratio(a, b):
        u, v = sample(a), sample(b)
        ok = np.isfinite(u) & np.isfinite(v)
        ref = np.median(v[ok]) if ok.any() else np.nan
        return round(float(np.median(u[ok]) / ref), 4) if ref > 0 else None

    for site, target, reference, local_target, local in pairs:
        yield dict(
            site=site,
            matched_left=ratio(target, reference),
            matched_right_5mm=ratio(local_target, local),
            native_centers_5mm=centers(grid, image, tx, target).sum(),
        )


def dsc(grid, maps, frames, tx, target):
    volume, flow = maps["rCBV"], maps["rCBF"]

    def corners(image):
        indices = product(*[(0, n - 1) for n in image.GetSize()])
        return np.array([image.TransformIndexToPhysicalPoint(p) for p in indices])

    for image in [flow, *frames]:
        offsets = np.linalg.norm(corners(image) - corners(volume), axis=1)
        if image.GetSize() != volume.GetSize() or offsets.max() > 0.01:
            raise ValueError("DSC grid mismatch")
    region = centers(grid, volume, tx, target)
    low = xyz(volume)[region] <= 0
    baseline = np.median([xyz(im)[region] for im in frames], axis=0)
    return dict(
        centers=region.sum(),
        both_nonpositive=(low & (xyz(flow)[region] <= 0)).sum(),
        baseline_nonpositive_cbv=np.median(baseline[low]),
        baseline_positive_cbv=np.median(baseline[~low]),
    )


def main():
    p = parser(__doc__)
    p.add_argument("--dicom-dir", required=True, type=Path)
    args = p.parse_args()
    project = Project(args)
    settings = project.config["perfusion"]
    folder = project.work / "perfusion"
    with (folder / "map_inventory.csv").open() as stream:
        inventory = list(csv.DictReader(stream))
    with np.load(project.results / "pet/locations.npz") as locations:
        pairs = list(comparisons(project, locations))
        target = locations[settings["dsc_site"] + "_matched_target"]
    rows = []
    for visit in settings["visits"]:
        series = json.loads((project.work / f"access/{visit}.catalog.json").read_text())["series"]
        tx = sitk.ReadTransform(str(folder / f"tx/{visit}_guide.tfm"))
        with ZipFile(args.dicom_dir / f"{visit}.zip") as archive:
            selected = [r for r in inventory if r["visit"] == visit and r["same_frame"] == "True"]
            maps = {}
            for row in selected:
                (maps[row["map"]],) = stacks(archive, series[int(row["key"])], project.out)
            if visit == settings["dsc_visit"]:
                (guide,) = {int(row["guide"]) for row in selected}
                frames = list(stacks(archive, series[guide], project.out, settings["baseline_frames"]))
                check = dsc(project.grid, maps, frames, tx, target)
                save_rows(project.out / "dsc.csv", [dict(visit=visit, **check)])
            else:
                (image,) = maps.values()
                for result in asl(project.grid, image, tx, pairs):
                    rows.append(dict(visit=visit, **result))
    save_rows(project.out / "asl.csv", rows)


if __name__ == "__main__":
    main()
