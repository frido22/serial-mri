"""Postoperative fluid estimates from fixed seeds and a private search region."""

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from common import Project, parser, save_rows, xyz


def segment(score, t1, adc, threshold, domain, seed):
    connected = ndi.generate_binary_structure(3, 1)
    ball = ndi.iterate_structure(connected, 2)
    valid = domain & (score >= threshold) & (t1 > 0.10) & (adc > 0.05)
    opened = ndi.binary_opening(valid, structure=ball)
    region = ndi.binary_propagation(seed & opened, structure=connected, mask=opened)
    region = ndi.binary_dilation(region, structure=ball) & valid
    return ndi.binary_propagation(seed & region, structure=connected, mask=region)


def main():
    p = parser(__doc__)
    p.add_argument(
        "--regions", required=True, type=Path, help="Private seed, domain and reference masks"
    )
    args = p.parse_args()
    project = Project(args)
    with np.load(args.regions) as data:
        crop = tuple(slice(a, b) for a, b in data["bounds"])
        ref, seed, domain = data["reference"], data["seed"], data["domain"]

    def fraction(visit, sequence):
        image = project.array(visit, sequence)
        base = np.median(image[ref])
        center = np.median(image[crop][seed])
        if center == base:
            raise ValueError(f"No fluid contrast in {visit} {sequence}")
        return np.clip((image[crop] - base) / (center - base), -0.25, 1.25)

    rows, primary, independent = [], {}, {}
    for visit in project.followup:
        flair, t1, adc = [fraction(visit, name) for name in ("flair", "t1c", "adc")]
        scores = dict(primary=0.35 * flair + 0.40 * t1 + 0.25 * adc, independent=0.55 * t1 + 0.45 * adc)
        volumes = {}
        for name, cutoff in (
            ("strict", 0.64),
            ("primary", 0.50),
            ("broad", 0.36),
            ("independent", 0.50),
        ):
            mask = segment(scores.get(name, scores["primary"]), t1, adc, cutoff, domain, seed)
            if name != "independent":
                volumes[name + "_ml"] = round(mask.sum() / 1000, 2)
            if name in ("primary", "independent"):
                full = np.zeros_like(ref)
                full[crop] = mask
                (primary if name == "primary" else independent)[visit] = full
        rows.append(dict(visit=visit, **volumes))
    save_rows(project.out / "summary.csv", rows)
    np.savez_compressed(project.out / "cavity.npz", **primary)
    np.savez_compressed(project.out / "cavity_t1_adc.npz", **independent)
    visits = project.config["core_visits"]
    core = sum(primary[v].astype("uint16") for v in visits) > len(visits) // 2
    union = np.logical_or.reduce(list(independent.values()))

    def distance(mask):
        return ndi.distance_transform_edt(mask).astype("float32")

    np.savez_compressed(
        project.out / "geometry.npz",
        brain_depth=distance(xyz(project.grid) > 0),
        distance=distance(~core),
        min_t1_adc=distance(~union),
    )


if __name__ == "__main__":
    main()
