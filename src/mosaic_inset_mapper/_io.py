from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from mosaic_inset_mapper._drawing import draw_check, draw_overlay
from mosaic_inset_mapper._geometry import Candidate, Result
from mosaic_inset_mapper.config import LocateConfig


def load_gray(path: Path, config: LocateConfig | None = None) -> np.ndarray:
    """Read any OpenCV-supported image as 8-bit grayscale."""
    raw = np.fromfile(path, np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if image is None:
        raise ValueError(f"cannot read {path} as an image")
    if image.ndim == 3:
        if image.shape[2] >= 3:
            color = image[..., :3]
            if color.dtype not in (np.uint8, np.uint16):
                color = color.astype(np.float32)
            image = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        else:
            image = image[..., 0]
    if image.dtype == np.uint8:
        return image
    values = np.nan_to_num(image.astype(np.float32))
    conversion = (config or LocateConfig()).conversion
    low, high = np.percentile(values, conversion.percentiles)
    stretched = (values - low) / max(float(high - low), 1e-6) * 254 + 1
    # Zero marks empty mosaic, so it must survive the stretch.
    return np.where(values == 0, 0, np.clip(stretched, 1, 255)).astype(np.uint8)


def describe(candidate: Candidate) -> dict[str, object]:
    fit = candidate.best
    return {
        "corners": candidate.corners.round(2).tolist(),
        "rotation_deg": round(fit.rotation_deg, 3),
        "scale": round(fit.scale, 5),
        "transform": fit.transform.tolist(),
        "scores": {name: round(v, 3) for name, v in candidate.scores.items()},
        "tile_shifts": [[round(v, 1) for v in shift] for shift in candidate.shifts],
    }


def write_outputs(
    out_dir: Path,
    subset: np.ndarray,
    mosaic: np.ndarray,
    result: Result,
    inputs: dict[str, object],
    config: LocateConfig,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    location: dict[str, object] = dict.fromkeys(
        ("corners", "rotation_deg", "scale", "transform", "scores", "tile_shifts")
    )
    others = result.candidates
    if result.best is not None and result.status != "not_found":
        location = describe(result.best)
        others = result.candidates[1:]
    report = {
        "status": result.status,
        **location,
        "other_candidates": [describe(c) for c in others],
        "inputs": inputs,
    }
    (out_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    write_png(out_dir / "overlay.png", draw_overlay(mosaic, result))
    check = out_dir / "check.png"
    if result.best is not None:
        write_png(check, draw_check(subset, mosaic, result, config))
    else:
        check.unlink(missing_ok=True)


def write_png(path: Path, image: np.ndarray) -> None:
    cv2.imencode(".png", image)[1].tofile(path)
