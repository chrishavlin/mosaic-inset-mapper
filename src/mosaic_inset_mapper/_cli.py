from __future__ import annotations

import argparse
import logging
import sys
import tomllib
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path

import numpy as np

from mosaic_inset_mapper._core import locate_many
from mosaic_inset_mapper._drawing import draw_overlay
from mosaic_inset_mapper._io import load_gray, write_png, write_result
from mosaic_inset_mapper._result import Result
from mosaic_inset_mapper._timing import timed
from mosaic_inset_mapper.config import LocateConfig, MatchingConfig, _merge

logger = logging.getLogger(__name__)


def _parse_override(text: str) -> tuple[str, object]:
    key, separator, value = text.partition("=")
    key = ".".join(part.strip() for part in key.split("."))
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        parsed = tomllib.loads(f"value = {value}")
    except tomllib.TOMLDecodeError:
        parsed = {}
    if parsed.keys() != {"value"}:
        raise argparse.ArgumentTypeError(f"{key}: not a TOML value: {value!r}")
    return key, parsed["value"]


def _nest(key: str, value: object) -> dict[str, object]:
    for part in reversed(key.split(".")):
        value = {part: value}
    return value


def _build_config(
    path: Path | None,
    overrides: list[tuple[str, object]],
    scale_range: list[float] | None,
) -> LocateConfig:
    """Apply the file, then the flags, to the defaults."""
    config = LocateConfig()
    if path is not None:
        try:
            config = LocateConfig.from_toml(path)
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(f"--config {path}: {error}") from None
    changes = [_nest(key, value) for key, value in dict(overrides).items()]
    if scale_range is not None:
        for change in changes:
            matching = change.get("matching")
            if isinstance(matching, dict) and "scale_range" in matching:
                raise ValueError(
                    "give either --scale-range or --set matching.scale_range, not both"
                )
        changes.append(_nest("matching.scale_range", scale_range))
    for change in changes:
        config = _merge(config, change)
    return config


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, LocateConfig]:
    parser = argparse.ArgumentParser(
        description="Locate subset images in a mosaic.",
        usage="%(prog)s SUBSET [SUBSET ...] MOSAIC --out-dir DIR [--no-overlay] "
        "[--coarse-to-fine [--no-fallback]] [-v] [options]",
    )
    # Optional only so that --dump-config works without them.
    parser.add_argument(
        "images",
        type=Path,
        nargs="*",
        metavar="IMAGE",
        help="one or more subset images, then the mosaic",
    )
    parser.add_argument(
        "--out-dir", type=Path, help="folder for the results (required)"
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="write no overlay.png, and remove an old one",
    )
    parser.add_argument(
        "--config", type=Path, metavar="FILE", help="read settings from a TOML file"
    )
    parser.add_argument(
        "--set",
        type=_parse_override,
        action="append",
        default=[],
        dest="overrides",
        metavar="KEY=VALUE",
        help="override one setting, such as matching.ratio_test=0.8 (repeatable)",
    )
    parser.add_argument(
        "--scale-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="mosaic pixels per subset pixel (default: {:g} to {:g})".format(
            *MatchingConfig().scale_range
        ),
    )
    parser.add_argument(
        "--coarse-to-fine",
        action="store_true",
        help="faster two-pass search: a shrunken mosaic, then a full-resolution crop",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="with --coarse-to-fine, report not_found instead of searching the "
        "full mosaic when the two-pass search fails",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log per-stage timings to stderr",
    )
    parser.add_argument(
        "--dump-config",
        action="store_true",
        help="print the settings as TOML and exit",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('mosaic-inset-mapper')}",
    )
    # Unlike parse_args, this allows options between the optional positionals.
    args = parser.parse_intermixed_args(argv)
    try:
        config = _build_config(args.config, args.overrides, args.scale_range)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if args.no_fallback and not args.coarse_to_fine:
        parser.error("--no-fallback requires --coarse-to-fine")
    # A single path is a subset with the mosaic missing.
    paths = args.images
    args.subsets = paths[:-1] if len(paths) > 1 else paths
    args.mosaic = paths[-1] if len(paths) > 1 else None
    if args.dump_config:
        return args, config
    required = {
        "subset": args.subsets,
        "mosaic": args.mosaic,
        "--out-dir": args.out_dir,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    _check_outputs(parser, args.subsets, args.mosaic, args.out_dir)
    return args, config


def _result_dir(out_dir: Path, subset: Path, subsets: list[Path]) -> Path:
    return out_dir if len(subsets) == 1 else out_dir / subset.stem


def _check_outputs(
    parser: argparse.ArgumentParser,
    subsets: list[Path],
    mosaic: Path,
    out_dir: Path,
) -> None:
    stems: dict[str, Path] = {}
    for path in subsets:
        key = path.stem.casefold()
        if key in stems:
            parser.error(f"subsets need different file names: {stems[key]} and {path}")
        stems[key] = path
    sources = {path.resolve().parent for path in [*subsets, mosaic]}
    folders = [out_dir, *(_result_dir(out_dir, path, subsets) for path in subsets)]
    if any(folder.resolve() in sources for folder in folders):
        parser.error("--out-dir must not be a folder that holds an input image")


def _load(path: Path, config: LocateConfig, role: str) -> np.ndarray:
    with timed(logger, "load", path=path.name, role=role):
        return load_gray(path, config)


def _run(args: argparse.Namespace, config: LocateConfig) -> int:
    try:
        mosaic = _load(args.mosaic, config, "mosaic")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    overlay = args.out_dir / "overlay.png"
    if args.no_overlay:
        overlay.unlink(missing_ok=True)

    loaded: list[tuple[Path, np.ndarray]] = []
    unreadable: list[Path] = []

    def load_subsets() -> Iterator[np.ndarray]:
        for path in args.subsets:
            try:
                image = _load(path, config, "subset")
            except (OSError, ValueError) as error:
                print(f"error: {error}", file=sys.stderr)
                unreadable.append(path)
                continue
            loaded.append((path, image))
            yield image
            del image

    results: list[Result] = []
    labels: list[str] = []
    for result in locate_many(
        load_subsets(),
        mosaic,
        config=config,
        coarse_to_fine=args.coarse_to_fine,
        fallback=not args.no_fallback,
    ):
        path, subset = loaded.pop()
        folder = _result_dir(args.out_dir, path, args.subsets)
        inputs = {
            "subset": str(path.resolve()),
            "mosaic": str(args.mosaic.resolve()),
        }
        with timed(logger, "write", path=path.name):
            write_result(folder, subset, mosaic, result, inputs, config)
        del subset
        print(f"{result.status}: {folder / 'result.json'}")
        results.append(result)
        labels.append(path.stem)

    if results and not args.no_overlay:
        shown = labels if len(args.subsets) > 1 else None
        with timed(logger, "overlay"):
            write_png(overlay, draw_overlay(mosaic, results, shown))
    return 2 if unreadable else 0


def _enable_timings() -> logging.Handler:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    package = logging.getLogger("mosaic_inset_mapper")
    package.addHandler(handler)
    package.setLevel(logging.INFO)
    package.propagate = False
    return handler


def _disable_timings(handler: logging.Handler) -> None:
    package = logging.getLogger("mosaic_inset_mapper")
    package.removeHandler(handler)
    package.setLevel(logging.NOTSET)
    package.propagate = True


def main(argv: list[str] | None = None) -> int:
    args, config = parse_args(argv)
    if args.dump_config:
        print(config.to_toml(), end="")
        return 0
    handler = _enable_timings() if args.verbose else None
    try:
        with timed(logger, "run", subsets=len(args.subsets)):
            return _run(args, config)
    finally:
        if handler is not None:
            _disable_timings(handler)


if __name__ == "__main__":
    sys.exit(main())
