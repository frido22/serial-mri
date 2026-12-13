"""Compare native ADC to source diffusion pairs in 10⁻⁶ mm²/s."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pydicom
import SimpleITK as sitk

from common import Project, parser, read, save_rows, xyz


def frames(archive, series, prefix):
    (entry,) = (s for s in series if s["metadata"]["SeriesDescription"].startswith(prefix))
    for i in entry["members"]:
        with archive.open(archive.infolist()[i]) as stream:
            yield pydicom.dcmread(stream)


def scaling(ds):
    if "RealWorldValueMappingSequence" in ds:
        mapping = ds.RealWorldValueMappingSequence[0]
        if mapping.MeasurementUnitsCodeSequence[0].CodeValue != "10^-3 mm^2/s":
            raise ValueError("Unexpected ADC units")
        return 1000 * float(mapping.RealWorldValueSlope), 1000 * float(mapping.RealWorldValueIntercept)
    return float(ds.RescaleSlope), float(ds.RescaleIntercept)


def adc_stack(stack):
    axes = np.array(stack[0].ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(*axes)
    stack.sort(key=lambda ds: normal @ np.array(ds.ImagePositionPatient, float))
    positions = np.array([ds.ImagePositionPatient for ds in stack], float)
    steps = np.diff(positions @ normal)
    if np.ptp(steps) > 0.02 or min(steps) <= 0:
        raise ValueError("Irregular ADC slice spacing")
    pixels = np.stack([ds.pixel_array for ds in stack]).astype("float32")
    image = sitk.GetImageFromArray(pixels)
    image.SetDirection(np.vstack([axes, normal]).T.ravel())
    image.SetSpacing((*map(float, stack[0].PixelSpacing[::-1]), float(np.median(steps))))
    image.SetOrigin(tuple(positions[0]))
    (calibration,) = {scaling(ds) for ds in stack}
    return image, positions, calibration


def direct_adc(pairs, positions, image, b_tag):
    slices = {0: {}, 1000: {}}
    axes = np.array(image.GetDirection()).reshape(3, 3).T[:2].ravel()
    for ds in pairs:
        b = int(ds[b_tag].value[0])
        gap = np.linalg.norm(positions - np.array(ds.ImagePositionPatient, float), axis=1)
        i = gap.argmin()
        if (
            gap[i] > 0.01
            or b not in slices
            or i in slices[b]
            or float(ds.get("DiffusionBValue", b)) != b
            or not np.allclose(axes, ds.ImageOrientationPatient, atol=0.0001, rtol=0)
            or not np.allclose(image.GetSpacing()[:2], ds.PixelSpacing[::-1], atol=0.0001, rtol=0)
        ):
            raise ValueError("Invalid diffusion pair")
        pixels = ds.pixel_array.astype("float32")
        slices[b][i] = pixels * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
    low, high = [np.stack([slices[b][i] for i in range(len(positions))]) for b in (0, 1000)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((low > 0) & (high > 0), 1000 * np.log(low / high), np.nan).T


def decode(project, folder, visit):
    settings = project.config["diffusion"]
    catalog = json.loads((project.work / "access" / f"{visit}.catalog.json").read_text())
    path = folder / f"{visit}.zip"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != catalog["sha256"]:
            raise ValueError(f"Unexpected archive for {visit}")
    with zipfile.ZipFile(path) as archive:
        prefix = settings["other_scans"].get(visit, settings["adc_prefix"])
        stack = list(frames(archive, catalog["series"], prefix))
        native, positions, calibration = adc_stack(stack)
        direct = None
        if visit in settings["pairs"]:
            pairs = frames(archive, catalog["series"], settings["dwi_prefix"])
            direct = direct_adc(pairs, positions, native, int(settings["b_tag"], 16))
    return native, calibration, direct


def volume(data, grid):
    image = sitk.GetImageFromArray(data.T.astype("uint8"))
    image.CopyInformation(grid)
    return image


def transform(project, visit, target, native, mask):
    settings = project.config["diffusion"]
    if visit in settings["pairs"] and visit not in settings["refit"]:
        return sitk.ReadTransform(str(project.work / "diffusion" / f"{visit}_adc.tfm"))
    initial = sitk.ReadTransform(str(project.work / "perfusion/tx" / f"{visit}.tfm"))
    tx = sitk.Euler3DTransform(initial)
    reg = sitk.ImageRegistrationMethod()
    if target == "adc":
        reg.SetMetricAsCorrelation()
    else:
        reg.SetMetricAsMattesMutualInformation(48)
    reg.SetMetricFixedMask(mask)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(0.10, 141)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 0.004, 100, 0.5)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([3, 2, 1])
    reg.SetSmoothingSigmasPerLevel([1.5, 0.8, 0])
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetInitialTransform(tx, inPlace=True)
    reg.Execute(read(project.source(visit, target)), native)
    return tx


def main():
    p = parser(__doc__)
    p.add_argument("--dicom-dir", required=True, type=Path)
    p.add_argument("--mirror-axis", required=True, type=int, help="Midline x index on the private grid")
    args = p.parse_args()
    project = Project(args)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    with np.load(project.geometry) as fields:
        inner = fields["brain_depth"] > 3
        clear = fields["min_t1_adc"] > 5
    left = inner & (np.arange(len(inner))[:, None, None] < project.reference_stop)
    labels = left.astype("uint8")
    sites = {name: tuple(p.T) for name, p in project.sites().items()}
    for code, (x, y, z) in enumerate(sites.values(), 2):
        mirror = 2 * args.mirror_axis - x
        if mirror.min() < 0 or mirror.max() >= len(left):
            raise ValueError("Reflected site outside the grid")
        labels[x, y, z] = code * clear[x, y, z]
        labels[mirror, y, z] = 0
    regions = volume(labels, project.grid)
    mask = volume(inner, project.grid)
    rows, ratios = [], []
    settings = project.config["diffusion"]
    for visit in (*settings["pairs"], *settings["other_scans"]):
        native, (slope, bias), direct = decode(project, args.dicom_dir, visit)
        adc = xyz(native) * slope + bias
        targets = ("adc",) if visit in settings["pairs"] else ("adc", "flair")
        for target in targets:
            tx = transform(project, visit, target, native, mask)
            lab = xyz(
                sitk.Resample(
                    regions, native, tx.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
                )
            )
            for code, site in enumerate(("left", *sites), 1):
                keep = (lab == code) & (adc > 0)
                if not keep.any():
                    raise ValueError(f"No ADC samples at {visit} {site}")
                rows.append(
                    dict(
                        visit=visit,
                        registration=target,
                        site=site,
                        n=keep.sum(),
                        adc=np.median(adc[keep]),
                        direct=np.nanmedian(direct[keep]) if direct is not None else "",
                    )
                )
        if visit in settings["calibration_visits"]:
            supplied = project.array(visit, "adc").astype(float)
            for scale, data in [("supplied", supplied), ("mapped", supplied * slope + bias)]:
                ref = np.median(data[left & (data > 0)])
                for site, index in sites.items():
                    ratios.append(
                        dict(visit=visit, scale=scale, site=site, ratio=np.median(data[index]) / ref)
                    )
    save_rows(project.out / "adc.csv", rows)
    if ratios:
        save_rows(project.out / "adc_scaling.csv", ratios)


if __name__ == "__main__":
    main()
