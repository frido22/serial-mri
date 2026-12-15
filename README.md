# Serial MRI

Measure changes in FLAIR signal at fixed sites and in tissue surrounding a surgical cavity. Compare raw and bias-corrected thresholds with a segmentation mask. Check the same locations on T2, diffusion and precontrast T1.

| Question | Code |
| --- | --- |
| How does the fluid boundary affect the measurement? | [Cavity masks](mri/cavity.py) |
| How much tissue entered or left the bright category? | [FLAIR definitions](mri/fields.py) · [Comparison periods](mri/periods.py) |
| Does the change persist across sequences and visits? | [Overlap](mri/overlap.py) · [Fixed sites](mri/sites.py) |
| What do the original acquisitions show? | [FLAIR trajectory](mri/trajectory.py) · [T2](mri/t2.py) · [ADC](mri/diffusion.py) · [T1 subtraction](mri/subtraction.py) |
| How do perfusion and uptake compare with nearby tissue? | [Perfusion](mri/perfusion.py) · [PET](mri/pet.py) |

## Inputs

The workflow starts from a prepared study on a 1 mm RAS grid. Images, masks, transforms, study settings and report text stay outside Git. Use an authorized private workspace for all inputs and outputs.

| Environment variable | Input |
| --- | --- |
| `PROJECT` | Study directory with `inventory/visits.json`, aligned images, native volumes, transforms, DICOM catalogs and model masks |
| `CONFIG` | Study JSON with visit groups, region keys and acquisition settings |
| `DICOM_DIR` | Original visit and PET archives in catalog order |
| `REGIONS` | NPZ with `reference`, `seed`, `domain` and crop `bounds` |
| `AXIS` | Midline x index for matching reference tissue |
| `REVIEW` | Reviewed JSON with page content, slice selections and figure labels |
| `OUT` | New private output directory |

Each visit has an `id`, ISO `date` and paths to `flair`, `t1c` and `adc`. The [loader](mri/common.py) reads two fixed regions from `site_file` using `site_keys`. Each entry in `windows` pairs earlier and later visit lists. The first pair is primary. Each period requires a strict majority of its scans. The separate `secondary` pair checks agreement on other dates.

The timeline, FLAIR and T2 ratios, and scanner table use every visit in `followup`. The chart block takes the DICOM model name and a display label. Marker groups come from the FLAIR headers. Matching station and serial identifiers receive the same anonymous unit code.

The image panels illustrate dates from that timeline. The T2 panels use the same slice levels and fixed outlines as the FLAIR views. The renderer interpolates each T2 volume directly onto the display plane. Ratios under the panels use the full 3D region on each scan's acquisition grid.

## Run

Use Python 3.12 and export the variables above. From the repository root run

```sh
python -m pip install -r requirements.txt
bash build.sh
```

[build.sh](build.sh) lists the steps in order. Each measurement script writes its own tables under `OUT`. The [renderer](mri/report.py) combines them with the reviewed text in `$OUT/report/review.pdf`. It uses Arial and Arial Bold from macOS by default. Pass `--fonts` to the renderer to select another font directory.

Interpretation requires review of the source images. Agreement between sequences cannot establish the cause of a change. The [MIT license](LICENSE) covers the code.
