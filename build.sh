#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${PROJECT:?}" "${CONFIG:?}" "${DICOM_DIR:?}" "${REGIONS:?}" "${AXIS:?}" "${REVIEW:?}" "${OUT:?}"

measure() {
    local script=$1 folder=$2
    shift 2
    python -B "mri/$script.py" --project "$PROJECT" --config "$CONFIG" --measurements "$OUT" --output "$OUT/$folder" "$@"
}

measure cavity cavity --regions "$REGIONS"
measure overlap symmetric
measure trajectory symmetric/trajectory --dicom-dir "$DICOM_DIR"
measure t2 panels --dicom-dir "$DICOM_DIR"
measure pet pet --dicom-dir "$DICOM_DIR" --mirror-axis "$AXIS"
measure sites sites
measure diffusion diffusion --dicom-dir "$DICOM_DIR" --mirror-axis "$AXIS"
measure subtraction subtraction
measure perfusion perfusion --dicom-dir "$DICOM_DIR"
measure report report --review "$REVIEW"
