from __future__ import annotations

import argparse
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

from mosaic_inset_mapper._core import locate
from mosaic_inset_mapper._io import load_gray, write_outputs
from mosaic_inset_mapper.config import LocateConfig, MatchingConfig, _merge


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
    parser = argparse.ArgumentParser(description="Locate a subset image in a mosaic.")
    # Optional only so that --dump-config works without them.
    parser.add_argument("subset", type=Path, nargs="?")
    parser.add_argument("mosaic", type=Path, nargs="?")
    parser.add_argument(
        "--out-dir", type=Path, help="folder for the results (required)"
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
    if args.dump_config:
        return args, config
    required = {
        "subset": args.subset,
        "mosaic": args.mosaic,
        "--out-dir": args.out_dir,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    sources = {args.subset.resolve().parent, args.mosaic.resolve().parent}
    if args.out_dir.resolve() in sources:
        parser.error("--out-dir must not be a folder that holds an input image")
    return args, config


def main(argv: list[str] | None = None) -> int:
    args, config = parse_args(argv)
    if args.dump_config:
        print(config.to_toml(), end="")
        return 0
    try:
        subset = load_gray(args.subset, config)
        mosaic = load_gray(args.mosaic, config)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    result = locate(subset, mosaic, config=config)
    inputs = {
        "subset": str(args.subset.resolve()),
        "mosaic": str(args.mosaic.resolve()),
    }
    write_outputs(args.out_dir, subset, mosaic, result, inputs, config)
    print(f"{result.status}: {args.out_dir / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
