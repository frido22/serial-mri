"""Match MRI controls and sample PET reconstructions."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pydicom
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from common import Project, parser, save_rows, xyz


def shapes(points, mirror, features, left):
    def quartiles(p):
        return np.percentile(features(p), [25, 50, 75], axis=0)

    baseline = quartiles(points)
    offsets = np.indices((17, 17, 17)).reshape(3, -1).T * 4 - 32
    candidates = []
    for delta in offsets[np.linalg.norm(offsets, axis=1) <= 32]:
        p = mirror + delta
        if p.min() < 0 or (p >= left.shape).any() or not left[tuple(p.T)].all():
            continue
        error = (quartiles(p) - baseline) / 0.1
        score = np.sqrt(np.mean(error**2) + (np.linalg.norm(delta) / 32) ** 2)
        candidates.append((score, p))

    used = np.zeros_like(left)
    count = 0
    for _, p in sorted(candidates, key=lambda pair: pair[0]):
        if not used[tuple(p.T)].any():
            used[tuple(p.T)] = True
            yield p
            count += 1
            if count == 6:
                break


def controls(project, brain, axis):
    left = (ndi.distance_transform_edt(brain) > 3) & (
        np.arange(len(brain))[:, None, None] < project.reference_stop
    )
    baseline = []
    for name in ("flair", "t1c", "adc"):
        image = project.array(project.config["baseline"], name)
        if name == "flair":
            weights = ndi.gaussian_filter(brain.astype("float32"), 1)
            image[brain] = ndi.gaussian_filter(image * brain, 1)[brain] / weights[brain]
        baseline.append(image / np.median(image[left]))

    def features(p):
        return np.column_stack([im[tuple(p.T)] for im in baseline])

    # Match reflected position and baseline signal jointly, allowing reuse.
    pool = np.argwhere(left)
    tree = cKDTree(np.c_[pool / 15, features(pool) / 0.1])
    result = {}
    for site, points in project.sites().items():
        mirror = points.copy()
        mirror[:, 0] = 2 * axis - points[:, 0]
        distance, index = tree.query(np.c_[mirror / 15, features(points) / 0.1])
        keep = distance <= 2
        if not keep.any():
            raise ValueError(f"No matched controls for {site}")
        result[f"{site}_matched_target"] = points[keep]
        result[f"{site}_matched_ref"] = pool[index[keep]]
        for i, shape in enumerate(shapes(points, mirror, features, left), 1):
            result[f"{site}_shape_{i}_ref"] = shape
    return result


def native_frame(slices):
    first = slices[0]
    u, v = np.asarray(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(u, v)
    pos = np.array([d.ImagePositionPatient for d in slices], float)
    order = np.argsort(pos @ normal)
    spacing = np.diff(pos[order] @ normal)
    if np.ptp(spacing) > 0.01 or spacing.min() < 1:
        raise ValueError("Irregular PET slice positions")
    if any(d.Units != "BQML" or d.DecayCorrection != "START" for d in slices):
        raise ValueError("Unexpected PET scaling")
    dy, dx = map(float, first.PixelSpacing)
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack((u * dx, v * dy, normal * spacing.mean()))
    affine[:3, 3] = pos[order[0]]
    data = [
        d.pixel_array.astype("float32") * float(d.RescaleSlope) + float(d.RescaleIntercept)
        for d in slices
    ]
    return np.stack(data)[order].transpose(2, 1, 0), affine


def frames(project, archive):
    catalog = json.loads((project.work / "access/PET.catalog.json").read_text())
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != catalog["sha256"]:
            raise ValueError("PET archive differs from catalog")
    series = {row["key"]: row["members"] for row in catalog["series"]}
    with zipfile.ZipFile(archive) as z:
        for key, start, end in project.config["pet_frames"]:
            slices = []
            for i in series[key]:
                with z.open(z.infolist()[i]) as stream:
                    d = pydicom.dcmread(stream)
                if (
                    float(d.FrameReferenceTime) == start * 60000
                    and int(d.ActualFrameDuration) == (end - start) * 60000
                ):
                    slices.append(d)
            if len(slices) < 2:
                raise ValueError("Missing PET frame")
            data, affine = native_frame(slices)
            yield f"{start}_{end}", data, affine


def measure(project, archive, brain, regions):
    transform = np.loadtxt(project.work / "pet/array_to_native_lps.txt")
    shifts = np.vstack(
        [np.zeros((1, 3), int)] + [np.eye(3, dtype=int) * d for d in (-3, -2, -1, 1, 2, 3)]
    )
    for window, data, affine in frames(project, archive):
        tx = np.linalg.inv(affine) @ transform

        def median(p):
            coords = p @ tx[:3, :3].T + tx[:3, 3]
            return np.median(ndi.map_coordinates(data, coords.T, order=1, output=np.float64))

        for site in project.site_names:
            ratios = []
            for shift in shifts:
                target = regions[f"{site}_matched_target"] + shift
                ref = regions[f"{site}_matched_ref"] + shift
                keep = brain[tuple(target.T)] & brain[tuple(ref.T)]
                ratios.append(round(median(target[keep]) / median(ref[keep]), 4))
            yield dict(
                volume=window,
                group=site,
                ratio=ratios[0],
                shift_min=min(ratios),
                shift_max=max(ratios),
                shift_at_max_mm=np.linalg.norm(shifts[np.argmax(ratios)]),
            )


def main():
    p = parser(__doc__)
    p.add_argument("--mirror-axis", required=True, type=int, help="Midline x index on the private grid")
    p.add_argument(
        "--dicom-dir", type=Path, help="Directory containing PET.zip. Omit for controls only."
    )
    args = p.parse_args()
    project = Project(args)
    brain = xyz(project.grid) > 0
    regions = controls(project, brain, args.mirror_axis)
    np.savez_compressed(project.out / "locations.npz", **regions)
    if args.dicom_dir:
        rows = list(measure(project, args.dicom_dir / "PET.zip", brain, regions))
        save_rows(project.out / "native_summary.csv", rows)


if __name__ == "__main__":
    main()
