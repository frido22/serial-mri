"""Sample fixed-site FLAIR trajectories and compare anonymized device groups."""

import json
from pathlib import Path
import zipfile

import numpy as np
import pydicom
from scipy import ndimage as ndi
import SimpleITK as sitk

from common import Project, parser, read, save_rows, xyz


def seconds(value):
    t = str(value)
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + float(t[4:])


def protocol(project, folder):
    # Preserve device equivalence, without exporting serial numbers or stations.
    groups, rows = {}, []
    for visit in project.config["protocol_visits"]:
        base = project.work / "access" / visit
        series = json.loads(base.with_suffix(".catalog.json").read_text())["series"]
        selection = json.loads(base.with_suffix(".extracted.json").read_text())
        starts, injections = {}, set()
        with zipfile.ZipFile(folder / f"{visit}.zip") as z:
            for seq in ("FLAIR", "T2"):
                stack = series[selection[seq]]
                headers = []
                for j in stack["members"]:
                    with z.open(z.infolist()[j]) as stream:
                        headers.append(pydicom.dcmread(stream, stop_before_pixels=True))
                times = [seconds(h.AcquisitionTime) for h in headers if h.get("AcquisitionTime")]
                if times:
                    starts[seq] = min(times)
                injections.update(
                    seconds(h.ContrastBolusStartTime) for h in headers if h.get("ContrastBolusStartTime")
                )
                identifiers = {
                    (str(getattr(h, "DeviceSerialNumber", "")), str(getattr(h, "StationName", "")))
                    for h in headers
                }
                serial = next(iter(identifiers)) if len(identifiers) == 1 else None
                group = groups.setdefault(serial, len(groups) + 1) if serial and all(serial) else ""
                first = headers[0]
                axes = np.asarray(first.ImageOrientationPatient, float).reshape(2, 3)
                zpos = np.asarray([h.ImagePositionPatient for h in headers]) @ np.cross(*axes)
                step = np.median(np.diff(np.sort(zpos)))
                rows.append(
                    dict(
                        visit=visit,
                        sequence=seq,
                        device_group=group,
                        model=first.ManufacturerModelName,
                        slices=len(headers),
                        spacing_mm=round(float(step), 4),
                        contrast_tags=sum(bool(getattr(h, "ContrastBolusAgent", "")) for h in headers),
                    )
                )
        for row in rows[-2:]:
            start = starts.get(row["sequence"])
            row["from_flair_s"] = (
                round(start - starts["FLAIR"], 2) if start is not None and "FLAIR" in starts else ""
            )
            row["from_injection_s"] = (
                round(start - next(iter(injections)), 2)
                if start is not None and len(injections) == 1
                else ""
            )
    save_rows(project.out / "protocol.csv", rows)


def main():
    p = parser(__doc__)
    p.add_argument("--dicom-dir", type=Path, help="Optional original study archives for protocol checks")
    args = p.parse_args()
    project = Project(args)
    if args.dicom_dir:
        protocol(project, args.dicom_dir)
    changes = project.aligned(project.results / "symmetric/change.nii.gz")
    labels, n = ndi.label(changes == 2, ndi.generate_binary_structure(3, 2))
    if not n:
        raise ValueError("No loss component")
    loss = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    with np.load(project.geometry) as g:
        depth = g["brain_depth"]
    sample = np.zeros_like(changes, dtype="uint8")
    sample[(depth > 3) & (np.arange(len(sample))[:, None, None] < project.reference_stop)] = 1
    sample[loss] = len(project.site_names) + 2
    for i, points in enumerate(project.sites().values(), 2):
        sample[tuple(points.T)] = i
    project.write_labels("regions.nii.gz", sample)
    labels = sitk.GetImageFromArray(sample.T)
    labels.CopyInformation(project.grid)
    perf = project.work / "perfusion"
    rows = []
    for visit in project.followup:
        moving = read(perf / f"{visit}_ref.nii.gz")
        tx = sitk.ReadTransform(str(perf / "tx" / f"{visit}.tfm"))
        mask = sitk.Resample(
            labels, moving, tx.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
        )
        v, m = xyz(moving), xyz(mask)
        ref = np.median(v[m == 1])
        for j, name in enumerate((*project.site_names, project.loss_name), 2):
            values = v[m == j]
            if not len(values) or not ref > 0:
                raise ValueError(f"Missing coverage for {visit}, {name}")
            rows.append(
                dict(
                    visit=visit,
                    region=name,
                    samples=len(values),
                    median=np.median(values),
                    reference=ref,
                    relative=round(float(np.median(values) / ref), 5),
                )
            )
    save_rows(project.out / "native_grid.csv", rows)


if __name__ == "__main__":
    main()
