"""Screen matched T1 pairs for focal enhancement at the fixed sites."""

import numpy as np
import SimpleITK as sitk

from common import Project, parser, read, same_grid, save_rows, xyz


def aligned(folder, stem, grid):
    image = read(folder / f"{stem}.nii.gz")
    transform = sitk.ReadTransform(str(folder / f"{stem}.tfm"))
    return xyz(sitk.Resample(image, grid, transform, sitk.sitkLinear, 0, sitk.sitkFloat32))


def main():
    project = Project(parser(__doc__).parse_args())
    folder = project.work / "native_t1"
    with np.load(project.geometry) as fields:
        depth = fields["brain_depth"]
    left = (depth > 3) & (np.arange(len(depth))[:, None, None] < project.reference_stop)
    regions = {name: tuple(p.T) for name, p in project.sites().items()}
    rows = []
    for visit in project.followup:
        grid = read(project.source(visit, "t1c"))
        if not same_grid(grid, project.grid):
            raise ValueError(f"Grid mismatch for {visit}")
        pre = aligned(folder, f"{visit}-pre", grid)
        post = aligned(folder, f"{visit}-post", grid)
        valid = (pre > 0) & (post > 0)
        control = left & valid
        if not control.any():
            raise ValueError(f"No paired reference tissue for {visit}")
        delta = post / np.median(post[control]) - pre / np.median(pre[control])
        cutoff = np.quantile(delta[control], 0.99)
        for region, index in regions.items():
            values = delta[index][valid[index]]
            rows.append(
                dict(
                    visit=visit,
                    region=region,
                    valid=len(values),
                    left_p99=cutoff,
                    above=np.count_nonzero(values > cutoff),
                )
            )
    save_rows(project.out / "subtraction.csv", rows)


if __name__ == "__main__":
    main()
