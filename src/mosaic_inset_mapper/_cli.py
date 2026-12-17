from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from mosaic_inset_mapper._core import locate
from mosaic_inset_mapper._io import load_gray, write_outputs
from mosaic_inset_mapper.config import LocateConfig, MatchingConfig


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locate a subset image in a mosaic.")
    parser.add_argument("subset", type=Path)
    parser.add_argument("mosaic", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--scale-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="mosaic pixels per subset pixel (default: {:g} to {:g})".format(
            *MatchingConfig().scale_range
        ),
    )
    args = parser.parse_args(argv)
    if (
        args.scale_range
        and not 0 < args.scale_range[0] <= args.scale_range[1] < math.inf
    ):
        parser.error("--scale-range needs finite 0 < MIN <= MAX")
    sources = {args.subset.resolve().parent, args.mosaic.resolve().parent}
    if args.out_dir.resolve() in sources:
        parser.error("--out-dir must not be a folder that holds an input image")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scale_range = tuple(args.scale_range) if args.scale_range else None
    config = LocateConfig()
    try:
        subset = load_gray(args.subset, config)
        mosaic = load_gray(args.mosaic, config)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    result = locate(subset, mosaic, scale_range, config=config)
    inputs = {
        "subset": str(args.subset.resolve()),
        "mosaic": str(args.mosaic.resolve()),
        "scale_range": scale_range or config.matching.scale_range,
    }
    write_outputs(args.out_dir, subset, mosaic, result, inputs, config)
    print(f"{result.status}: {args.out_dir / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
