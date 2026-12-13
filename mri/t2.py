"""Measure T2 across all slices on each acquisition grid."""

import numpy as np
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
    return labels


def project_mask(values, grid, native, tx):
    image = sitk.GetImageFromArray(values.T.astype("uint8"))
    image.CopyInformation(grid)
    return sitk.Resample(image, native, tx.GetInverse(), sitk.sitkNearestNeighbor)


def main():
    project = Project(parser(__doc__).parse_args())
    sites = project.sites()
    masks = regions(project, sites)
    rows = []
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
                    reference=float(ref),
                    site_left=round(float(site / ref), 5),
                    surround_left=round(float(nearby / ref), 5),
                )
            )
    save_rows(project.out / "native_grid.csv", rows)


if __name__ == "__main__":
    main()
