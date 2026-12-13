"""Compare fixed sites with repeat FLAIR selections and left-sided controls."""

import numpy as np
from scipy import ndimage as ndi

from common import Project, parser, save_rows, xyz

SEQUENCES = ("flair", "t2", "adc", "pre")


def selection(project, sites, interior, left):
    brain = xyz(project.grid) > 0
    weight = ndi.gaussian_filter(brain.astype("float32"), 1)

    def rank(visit):
        image = ndi.gaussian_filter(project.array(visit, "flair") * brain, 1)
        image[brain] /= weight[brain]
        reference = np.sort(image[left])
        image[brain] = np.searchsorted(reference, image[brain]) / len(reference)
        return image

    rows = []
    for early, late in project.config["selection_pairs"]:
        before, after = rank(early), rank(late)
        rising = interior & (after >= 0.975) & (after - before >= 0.25)
        labels, _ = ndi.label(rising, ndi.generate_binary_structure(3, 2))
        sizes = np.bincount(labels.ravel())
        for site, points in sites.items():
            hits = np.bincount(labels[tuple(points.T)], minlength=len(sizes))
            dice = 2 * hits / (sizes + len(points))
            dice[0] = 0
            dice[sizes < 100] = 0
            best = dice.argmax()
            rows.append(
                dict(
                    site=site,
                    early=early,
                    late=late,
                    n=len(points),
                    matched_n=sizes[best] if best else 0,
                    dice=dice[best],
                )
            )
    save_rows(project.out / "site_overlap.csv", rows)


def sample(project, regions, left):
    samples, scaled = {}, {}
    for visit in project.config["sample_visits"]:
        for (site, region), points in regions.items():
            if not len(points):
                raise ValueError(f"Empty region for {site} {region}")
            samples[visit, site, region] = dict(visit=visit, site=site, region=region, n=len(points))
        for seq in SEQUENCES:
            image = project.array(visit, seq)
            reference = image[left & (image > 0)]
            lo, mid, hi = np.percentile(reference, [25, 50, 75])
            if not hi > lo or not mid > 0:
                raise ValueError(f"Invalid left reference for {visit} {seq}")
            median = np.median(reference)
            for (site, region), points in regions.items():
                value = np.median(image[tuple(points.T)])
                samples[visit, site, region][seq] = round(float(value / median), 6)
                scaled[visit, site, region, seq] = (value - mid) / (hi - lo)
    save_rows(project.out / "region_samples.csv", list(samples.values()))
    return samples, scaled


def compare(project, regions, samples, scaled):
    drift, shifts = [], []
    before, after = project.config["baseline"], project.config["drift_visit"]
    for site in project.site_names:
        controls = [r for s, r in regions if s == site and r.startswith("shape_")]
        if not controls:
            raise ValueError(f"Missing left controls for {site}")
        names = ["site", "site5", *controls]
        for seq in SEQUENCES:
            delta = {r: samples[after, site, r][seq] - samples[before, site, r][seq] for r in names}
            drift.append(
                dict(
                    site=site,
                    sequence=seq,
                    site_delta=delta["site"],
                    site5_delta=delta["site5"],
                    controls=len(controls),
                    max_abs_left_drift=max(abs(delta[r]) for r in controls),
                )
            )

        for region in names:
            gaps = {}
            for seq in SEQUENCES:
                sign = -1 if seq == "pre" else 1
                early, late = [
                    [sign * scaled[v, site, region, seq] for v in group] for group in project.primary
                ]
                gaps[seq] = min(late) - max(early)
            shifts.append(dict(site=site, region=region, **gaps, all_match=min(gaps.values()) > 0))
    save_rows(project.out / "drift.csv", drift)
    save_rows(project.out / "iqr.csv", shifts)


def main():
    p = parser(__doc__)
    args = p.parse_args()
    project = Project(args)
    with np.load(project.geometry) as geometry:
        interior = geometry["brain_depth"] > 3
        distance = geometry["min_t1_adc"]
    left = interior & (np.arange(len(interior))[:, None, None] < project.reference_stop)
    sites = project.sites()
    selection(project, sites, interior, left)

    regions = {}
    with np.load(project.results / "pet/locations.npz") as controls:
        for site, points in sites.items():
            regions[site, "site"] = points
            regions[site, "site5"] = points[distance[tuple(points.T)] > 5]
            for key in controls.files:
                if key.startswith(site + "_shape_") and key.endswith("_ref"):
                    regions[site, key.removeprefix(site + "_").removesuffix("_ref")] = controls[key]
    samples, scaled = sample(project, regions, left)
    compare(project, regions, samples, scaled)


if __name__ == "__main__":
    main()
