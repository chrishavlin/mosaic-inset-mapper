from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import cv2
import numpy as np

from mosaic_inset_mapper._drawing import draw_check
from mosaic_inset_mapper._result import Result
from mosaic_inset_mapper.config import LocateConfig

SCHEMA_VERSION = 1


def result_schema() -> dict[str, object]:
    """The JSON Schema (draft 2020-12) of `result.json`, parsed."""
    path = resources.files("mosaic_inset_mapper").joinpath("result.schema.json")
    return json.loads(path.read_text(encoding="utf-8"))


def to_gray8(
    image: np.ndarray, *, bgr: bool = False, config: LocateConfig | None = None
) -> np.ndarray:
    """Reduce an (H, W) or (H, W, 1 to 4) array to 8-bit grayscale.

    Color is read as RGB, or BGR if `bgr` is set, and alpha is ignored. With one
    or two channels the first is used. 8-bit gray passes through unchanged; other
    types are stretched between `config.conversion.percentiles`.

    Zero means empty and stays 0, and NaN becomes 0, so in float data where 0 is
    a real value those pixels are treated as empty.
    """
    channels = image.shape[2] if image.ndim == 3 else 1
    if image.ndim not in (2, 3) or not 1 <= channels <= 4 or not image.size:
        raise ValueError(
            f"image must be (H, W) or (H, W, 1 to 4) and not empty, got {image.shape}"
        )
    if channels >= 3:
        color = image[..., :3]
        if color.dtype not in (np.uint8, np.uint16):
            color = color.astype(np.float32)
        code = cv2.COLOR_BGR2GRAY if bgr else cv2.COLOR_RGB2GRAY
        image = cv2.cvtColor(color, code)
    elif image.ndim == 3:
        image = image[..., 0]
    if image.dtype == np.uint8:
        return image
    values = np.nan_to_num(image.astype(np.float32))
    conversion = (config or LocateConfig()).conversion
    low, high = np.percentile(values, conversion.percentiles)
    stretched = (values - low) / max(float(high - low), 1e-6) * 254 + 1
    # Zero marks empty mosaic, so it must survive the stretch.
    return np.where(values == 0, 0, np.clip(stretched, 1, 255)).astype(np.uint8)


def load_gray(path: Path, config: LocateConfig | None = None) -> np.ndarray:
    """Read any OpenCV-supported image as 8-bit grayscale, as `to_gray8` does."""
    raw = np.fromfile(path, np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if image is None:
        raise ValueError(f"cannot read {path} as an image")
    if image.ndim == 3 and image.shape[2] > 4:
        image = image[..., :3]
    return to_gray8(image, bgr=True, config=config)


def write_result(
    out_dir: Path,
    subset: np.ndarray,
    mosaic: np.ndarray,
    result: Result,
    inputs: dict[str, object],
    config: LocateConfig,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": SCHEMA_VERSION,
        **result.to_dict(),
        "inputs": inputs,
        "config": config.to_dict(),
    }
    (out_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    check = out_dir / "check.png"
    if result.status != "not_found" or result.other_candidates:
        write_png(check, draw_check(subset, mosaic, result, config))
    else:
        check.unlink(missing_ok=True)


def write_png(path: Path, image: np.ndarray) -> None:
    cv2.imencode(".png", image)[1].tofile(path)
