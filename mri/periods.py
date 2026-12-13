"""Compare the four FLAIR definitions under the same spatial and temporal rules."""

import numpy as np

from common import save_rows
from fields import classify


def select(methods, visits, name):
    return {visit: methods[visit][name] for visit in visits}


def sectors(project, indices):
    x, y, z = indices
    limits = project.config["sectors"]
    masks = [
        (y < limits["y_low"]) & (x >= limits["x"]),
        (y >= limits["y_high"]) & (z >= limits["z"]),
        x < limits["x"],
    ]
    return np.select(masks, [*project.site_names, project.loss_name], default="other")


def summarize(project, methods, eligible, depth, fluid):
    index = np.where(eligible)
    sector = sectors(project, index)
    wide = (depth[index] > 3) & (fluid[index] > 5)
    main = np.ones(len(sector), dtype=bool)
    rows = []
    for method in ("raw", "corrected", "model", "combined"):
        maps = {v: layers[method][index] for v, layers in methods.items()}
        windows = project.windows if method == "combined" else [project.primary]
        for before, after in windows:
            classes = classify(maps, before, after, main)
            for margin, keep in (("main", main), ("wide", wide)):
                for side in ("all", *project.site_names, project.loss_name, "other"):
                    where = keep if side == "all" else keep & (sector == side)
                    _, gain, loss, same = np.bincount(classes[where], minlength=4)
                    rows.append(
                        dict(
                            early="+".join(before),
                            late="+".join(after),
                            method=method,
                            margin=margin,
                            sector=side,
                            gain=gain,
                            loss=loss,
                            persistent=same,
                            net=gain - loss,
                        )
                    )
    save_rows(project.out / "periods.csv", rows)
