"""Compute the raw, N4, model and combined FLAIR labels."""

import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk

from common import xyz


def n4(project, visit):
    path = project.work / "bias" / f"{visit}.nii.gz"
    if path.exists():
        return project.aligned(path)
    # Work in original storage order to keep the shrink grid unchanged.
    image = sitk.ReadImage(str(project.source(visit, "flair")), sitk.sitkFloat32)
    brain = sitk.ReadImage(str(project.volumes / "brainmask.nii.gz"), sitk.sitkUInt8) > 0
    estimator = sitk.N4BiasFieldCorrectionImageFilter()
    estimator.SetMaximumNumberOfIterations([50, 50, 30, 20])
    estimator.Execute(sitk.Shrink(image, [3] * 3), sitk.Shrink(brain & (image > 0), [3] * 3))
    corrected = image / sitk.Exp(estimator.GetLogBiasFieldAsImage(image))
    return xyz(sitk.DICOMOrient(corrected, "RAS"))


def layers(votes):
    return dict(
        raw=votes[0],
        corrected=votes[1],
        model=votes[2],
        combined=np.sum(votes, axis=0, dtype="uint8") >= 2,
    )


def rebuild(project, visits):
    brain = xyz(project.grid) > 0
    depth = ndi.distance_transform_edt(brain).astype("float32")
    reference = (depth > 3) & (np.arange(brain.shape[0])[:, None, None] < project.reference_stop)
    weight = np.maximum(ndi.gaussian_filter(brain.astype("float32"), 1), 0.001)

    def threshold(image, fluid):
        smooth = ndi.gaussian_filter(image * brain, 1) / weight
        above = (smooth > np.percentile(smooth[reference], 99.5)) & brain & ~fluid
        labels, _ = ndi.label(above, ndi.generate_binary_structure(3, 2))
        keep = np.bincount(labels.ravel()) >= 100
        keep[0] = False
        return keep[labels]

    maps = {}
    with np.load(project.cavity / "cavity.npz") as masks:
        for visit in visits:
            folder = "holdout_snapshots" if visit in project.config["holdout_visits"] else "snapshots"
            model = project.root / "raidionics" / folder / visit / "flair/FLAIRChanges_refined.nii.gz"
            fluid = masks[visit]
            votes = [
                threshold(project.array(visit, "flair"), fluid),
                threshold(n4(project, visit), fluid),
                project.aligned(model) > 0,
            ]
            maps[visit] = layers(votes)
    with np.load(project.geometry) as geometry:
        return depth, geometry["distance"], geometry["min_t1_adc"], reference, maps


def classify(maps, before, after, eligible):
    def majority(group):
        return sum(maps[v].astype("uint8") for v in group) > len(group) // 2

    early, late = majority(before), majority(after)
    return np.select(
        [eligible & late & ~early, eligible & early & ~late, eligible & early & late],
        [1, 2, 3],
        default=0,
    )
