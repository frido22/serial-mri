"""Private workspace I/O. Arrays are in canonical RAS index order (x, y, z)."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--project", type=Path, required=True, help="Private review workspace")
    p.add_argument("--config", type=Path, required=True, help="Private study JSON")
    p.add_argument("--volumes", type=Path, help="Override parent of aligned source volumes")
    p.add_argument(
        "--output", type=Path, required=True, help="New private directory outside this checkout"
    )
    p.add_argument("--measurements", type=Path, help="Use newly computed masks and results")
    return p


def save_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return sitk.DICOMOrient(sitk.ReadImage(str(path), sitk.sitkFloat32), "RAS")


def xyz(im):
    return sitk.GetArrayFromImage(im).transpose(2, 1, 0)


def same_grid(a, b):
    def geometry(im):
        return im.GetOrigin() + im.GetDirection() + im.GetSpacing()

    return a.GetSize() == b.GetSize() and np.allclose(geometry(a), geometry(b), atol=1e-4, rtol=0)


class Project:
    def __init__(self, args):
        os.umask(0o077)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
        self.config = json.loads(args.config.read_text())
        self.followup = self.config["followup"]
        self.windows = self.config["windows"]
        self.primary = self.windows[0]
        self.reference_stop = self.config["reference_stop"]
        self.site_names = tuple(self.config["site_keys"])
        self.loss_name = self.config["loss_name"]
        if len(self.site_names) != 2 or self.loss_name in self.site_names:
            raise ValueError("Specify two fixed sites and a distinct loss region")
        self.root = args.project.resolve()
        self.work = self.root / "longitudinal"
        self.results = args.measurements.resolve() if args.measurements else self.work
        self.cavity = self.results / "cavity"
        self.geometry = (self.cavity if args.measurements else self.work / "field") / "geometry.npz"
        self.out = args.output.resolve()
        if self.out.is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError("Use a private output directory outside this checkout")
        entries = json.loads((self.root / "inventory/visits.json").read_text())
        self.rows = {row["id"]: row for row in entries}
        if len(self.rows) != len(entries):
            raise ValueError("Visit identifiers must be unique")
        required = set(self.followup)
        for before, after in self.windows:
            if not before or not after or set(before) & set(after):
                raise ValueError("Periods must be nonempty and disjoint")
            required.update(before + after)
        if not required.issubset(self.rows):
            raise ValueError("Configured visits are missing from the index")
        self.volumes = args.volumes or Path(entries[0]["flair"]).parent
        self.grid = read(self.volumes / "brainmask.nii.gz")
        if not np.allclose(self.grid.GetSpacing(), 1, atol=1e-4):
            raise ValueError("This protocol requires a 1 mm reference grid")
        self.out.mkdir(mode=0o700, parents=True, exist_ok=False)

    def sites(self):
        with np.load(self.root / self.config["site_file"]) as points:
            return {name: points[k] for name, k in self.config["site_keys"].items()}

    def exclusion(self, inside):
        # Keep other components out of the local controls.
        model = self.aligned(self.root / self.config["exclusion_mask"])
        groups, _ = ndi.label((model == 1) & inside, ndi.generate_binary_structure(3, 2))
        keep = np.bincount(groups.ravel()) >= 100
        keep[0] = False
        for points in self.sites().values():
            keep[groups[tuple(points.T)]] = False
        return keep[groups]

    def aligned(self, path):
        im = read(path)
        if not same_grid(im, self.grid):
            raise ValueError(f"Grid mismatch for {path.name}")
        return xyz(im)

    def source(self, visit, name):
        return self.volumes / Path(self.rows[visit][name]).name

    def array(self, visit, name):
        if name in ("flair", "adc", "t1c"):
            return self.aligned(self.source(visit, name))
        return self.resample(visit, name, self.grid)

    def resample(self, visit, name, grid):
        if name == "t2":
            path = self.work / "t2" / f"{visit}_t2.nii.gz"
            transform = self.work / "t2" / f"{visit}_flair.tfm"
        elif name == "pre":
            path = self.work / "native_t1" / f"{visit}-pre.nii.gz"
            transform = self.work / "native_t1" / f"{visit}-pre.tfm"
        else:
            raise ValueError(name)
        tx = sitk.ReadTransform(str(transform))
        return xyz(sitk.Resample(read(path), grid, tx, sitk.sitkLinear, 0, sitk.sitkFloat32))

    def write_labels(self, name, values):
        image = sitk.GetImageFromArray(values.T.astype("uint8"))
        image.CopyInformation(self.grid)
        sitk.WriteImage(image, str(self.out / name))
