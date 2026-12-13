"""Measure T2 on the acquisition grid and export original slices."""

import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pydicom
from scipy.spatial import cKDTree
import SimpleITK as sitk

from common import Project, parser, read, save_rows, xyz


def regions(project, sites):
    with np.load(project.geometry) as geometry:
        inside = geometry["brain_depth"] > 3
        dry = geometry["min_t1_adc"] > 3
    left = inside & (np.arange(len(inside))[:, None, None] < project.reference_stop)
    labels = left.astype("uint8")
    for code, points in enumerate(sites.values(), 2):
        labels[tuple(points.T)] = code

    labels[project.exclusion(inside)] = 4
    points = np.argwhere(labels >= 2)
    lo = np.maximum(points.min(0) - 15, 0)
    box = tuple(map(slice, lo, points.max(0) + 16))
    candidates = np.argwhere(inside[box] & dry[box]) + lo
    distance, index = cKDTree(points).query(candidates)
    use = (distance > 5) & (distance <= 15)
    labels[tuple(candidates[use].T)] = 3 + labels[tuple(points[index[use]].T)]
    return labels, left


def project_mask(values, grid, native, tx):
    image = sitk.GetImageFromArray(values.T.astype("uint8"))
    image.CopyInformation(grid)
    return sitk.Resample(image, native, tx.GetInverse(), sitk.sitkNearestNeighbor)


def panels(project, folder, visit, sites, tx, white, mapped):
    base = project.work / "access" / visit
    key = json.loads(base.with_suffix(".extracted.json").read_text())["T2"]
    series = json.loads(base.with_suffix(".catalog.json").read_text())["series"][key]
    slices = []
    with zipfile.ZipFile(folder / f"{visit}.zip") as archive:
        for i in series["members"]:
            with archive.open(archive.infolist()[i]) as stream:
                d = pydicom.dcmread(stream)
            u, v = np.asarray(d.ImageOrientationPatient, float).reshape(2, 3)
            slices.append((d, u, v, np.cross(u, v), np.asarray(d.ImagePositionPatient, float)))
    for code, (name, points) in enumerate(sites.items(), 2):
        center = project.grid.TransformContinuousIndexToPhysicalPoint(points.mean(0))
        point = np.asarray(tx.TransformPoint(center))
        d, u, v, normal, origin = min(slices, key=lambda s: abs(s[3] @ (point - s[4])))
        sy, sx = map(float, d.PixelSpacing)
        if abs(u[0]) < 0.85 or abs(v[1]) < 0.85 or abs(sx - sy) > 0.001:
            raise ValueError(f"Unexpected T2 orientation or spacing at {visit}")
        x, y = round((point - origin) @ u / sx), round((point - origin) @ v / sy)
        h = round(project.config["t2_radius_mm"] / sx)
        crop = d.pixel_array[y - h : y + h + 1, x - h : x + h + 1]
        if crop.shape != (2 * h + 1, 2 * h + 1):
            raise ValueError(f"Truncated crop at {visit}, {name}")
        # Sample the measured labels at the original DICOM pixel centers.
        plane = sitk.Resample(
            mapped, [2 * h + 1, 2 * h + 1, 1], sitk.Transform(3, sitk.sitkIdentity),
            sitk.sitkNearestNeighbor, origin + (x - h) * sx * u + (y - h) * sy * v,
            (sx, sy, 1.0), np.column_stack((u, v, normal)).ravel().tolist(),
        )
        mask = sitk.GetArrayFromImage(plane)[0] == code
        if not mask.any():
            raise ValueError(f"Empty T2 outline at {visit}, {name}")
        if u[0] > 0:
            crop, mask = crop[:, ::-1], mask[:, ::-1]
        if v[1] < 0:
            crop, mask = crop[::-1], mask[::-1]
        values = crop.astype(float) * float(d.get("RescaleSlope", 1)) + float(
            d.get("RescaleIntercept", 0)
        )
        image = Image.fromarray(np.clip(255 * values / white, 0, 255).astype("uint8"))
        image.save(project.out / f"{visit}-{name}.png")
        np.save(project.out / f"{visit}-{name}.mask.npy", mask)
        yield dict(visit=visit, site=name, series_number=d.SeriesNumber, instance=d.InstanceNumber)


def main():
    p = parser(__doc__)
    p.add_argument("--dicom-dir", type=Path, help="Original study ZIPs for panel export")
    args = p.parse_args()
    project = Project(args)
    sites = project.sites()
    masks, left = regions(project, sites)
    rows, sources = [], []
    for visit in project.config["t2_visits"]:
        native = read(project.work / "t2" / f"{visit}_t2.nii.gz")
        tx = sitk.ReadTransform(str(project.work / "t2" / f"{visit}_flair.tfm"))
        mapped = project_mask(masks, project.grid, native, tx)
        labels = xyz(mapped)
        values = xyz(native)
        ref = np.median(values[(labels == 1) & (values > 0)])
        for code, name in enumerate(sites, 2):
            site = np.median(values[labels == code])
            nearby = np.median(values[labels == code + 3])
            if not np.isfinite([ref, site, nearby]).all() or ref <= 0:
                raise ValueError(f"Missing T2 coverage at {visit}, {name}")
            rows.append(
                dict(
                    visit=visit,
                    region=name,
                    site_left=round(float(site / ref), 5),
                    surround_left=round(float(nearby / ref), 5),
                )
            )
        if args.dicom_dir and visit in project.config["panel_visits"]:
            reference = xyz(project_mask(left, project.grid, native, tx))
            white = project.config["t2_window"] * np.median(values[(reference == 1) & (values > 0)])
            sources.extend(panels(project, args.dicom_dir, visit, sites, tx, white, mapped))
    save_rows(project.out / "native_grid.csv", rows)
    if sources:
        save_rows(project.out / "source_panels.csv", sources)


if __name__ == "__main__":
    main()
