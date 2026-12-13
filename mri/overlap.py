"""Measure directional change across two distinct sets of MRI visits."""

import numpy as np
from scipy import ndimage as ndi

from common import Project, parser, save_rows
from fields import classify, rebuild
from periods import select, sectors, summarize

SEQUENCES = ("t2", "adc", "pre")


def sample(project, contrast, region, reference):
    data = {}
    for visit in contrast[0] + contrast[1]:
        for modality in SEQUENCES:
            values = project.array(visit, modality)
            ref = values[reference & (values > 0)]
            if not len(ref) or not np.isfinite(ref).all():
                raise ValueError(f"Invalid reference for {visit} {modality}")
            data[visit, modality] = values[region] / np.median(ref)
    return data


def measure(contrast, data):
    # The weakest of all early-late differences is the limiting change.
    changes = []
    for modality in SEQUENCES:
        before, after = [np.stack([data[visit, modality] for visit in period]) for period in contrast]
        valid = np.isfinite(before).all(0) & np.isfinite(after).all(0)
        valid &= (before.min(0) > 0) & (after.min(0) > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            if modality == "pre":
                delta = 1 - after.max(0) / before.min(0)
            else:
                delta = after.min(0) / before.max(0) - 1
        changes.append(np.where(valid, delta, -np.inf))
    return np.minimum.reduce(changes)


def main():
    project = Project(parser(__doc__).parse_args())
    primary, secondary = project.primary, project.config["secondary"]
    visits = dict.fromkeys(v for pair in project.windows for period in pair for v in period)
    depth, distance, fluid, reference, methods = rebuild(project, visits)
    eligible = (distance <= 40) & (depth > 1) & (fluid > 2)
    summarize(project, methods, eligible, depth, fluid)
    maps = select(methods, visits, "combined")
    labels = classify(maps, *primary, eligible)
    gain = labels == 1
    if not gain.any():
        raise ValueError("No qualifying locations")
    project.write_labels("change.nii.gz", labels)
    save_rows(
        project.out / "change.csv",
        [
            {"class": name, "locations": int((labels == code).sum())}
            for code, name in enumerate(("gain", "loss", "persistent"), 1)
        ],
    )

    directional = measure(primary, sample(project, primary, eligible, reference))
    check = measure(secondary, sample(project, secondary, eligible, reference))
    first, other = directional[gain[eligible]], check[gain[eligible]]
    attribution = []
    both = (directional > 0) & (check > 0)
    first_site = project.site_names[0]
    for method in ("raw", "corrected", "model", "combined"):
        selected = classify(select(methods, visits, method), *primary, eligible) == 1
        include = selected[eligible]
        side = sectors(project, np.where(selected))
        attribution.append(
            {
                "method": method,
                "locations": include.sum(),
                "both": both[include].sum(),
                first_site: (side == first_site).sum(),
            }
        )
    save_rows(project.out / "definitions.csv", attribution)
    limiting = np.minimum(first, other)
    support = np.zeros_like(labels, dtype="uint8")
    support[gain] = 1 + (first > 0).astype("uint8") + 2 * (other > 0).astype("uint8")
    project.write_labels("support.nii.gz", support)
    scopes = {
        "original": np.ones(len(limiting), dtype=bool),
        "wider margin": (fluid[gain] > 5) & (depth[gain] > 3),
        "neither early scan bright": ~np.logical_or.reduce([maps[v][gain] for v in primary[0]]),
    }
    sector = sectors(project, np.where(gain))
    scopes.update({name: sector == name for name in project.site_names})
    selected = np.zeros_like(gain)
    for points in project.sites().values():
        selected[tuple(points.T)] = True
    scopes["outside"] = ndi.distance_transform_edt(~selected)[gain] > 5
    changes, spatial = [], []
    for name, keep in scopes.items():
        n = int(keep.sum())
        spatial.append(
            dict(
                region=name,
                n=n,
                first=int((first[keep] > 0).sum()),
                other=int((other[keep] > 0).sum()),
                both=int((limiting[keep] > 0).sum()),
            )
        )
        for cutoff in (0, 5, 10, 20):
            count = int((limiting[keep] > cutoff / 100).sum())
            changes.append(
                dict(
                    selection=name,
                    minimum_change_pct_exclusive=cutoff,
                    locations=n,
                    agree=count,
                    percent=round(100 * count / n, 1) if n else "",
                )
            )
    save_rows(project.out / "overlap.csv", changes)
    save_rows(project.out / "spatial.csv", spatial)


if __name__ == "__main__":
    main()
