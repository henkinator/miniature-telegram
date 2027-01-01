"""python -m plate_measure FOLDER, or four capture files"""
import argparse
import json
import sys
from pathlib import Path

from . import measure, measure_folder, read_capture
from .corner import finder
from .folder import NAMES


def main(argv=None):
    p = argparse.ArgumentParser(prog="plate_measure", description=(
        "Measure a plate from full-screen iMSNC camera captures, one per corner, each with "
        "the plate corner exactly under the green crosshair. Give one folder holding "
        + ", ".join(NAMES) + "; or four picture files, one per corner."))
    p.add_argument("captures", nargs="+", metavar="folder or capture.png")
    p.add_argument("--read-only", action="store_true",
                   help="only show the position read from each capture")
    p.add_argument("--px-per-mm", type=float, metavar="SCALE",
                   help="find each corner in the picture (folder only, needs plate_vision)")
    p.add_argument("--under-crosshair", action="append", default=[], metavar="NAME",
                   help="with --px-per-mm: a person has confirmed this picture, such as "
                        "'4 bottom left', has the corner exactly under the crosshair")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        is_folder = len(a.captures) == 1 and Path(a.captures[0]).is_dir() and not a.read_only
        if (a.px_per_mm is not None or a.under_crosshair) and not is_folder:
            raise ValueError("--px-per-mm and --under-crosshair need one folder.")
        if a.under_crosshair and a.px_per_mm is None:
            raise ValueError("--under-crosshair is only used with --px-per-mm.")
        if is_folder:
            locate = None if a.px_per_mm is None else finder(a.px_per_mm)
            readings, result = measure_folder(a.captures[0], locate, a.under_crosshair)
        else:
            readings = [read_capture(f) for f in a.captures]
            result = None if a.read_only else measure([(r.x, r.y) for r in readings])
    except ValueError as error:
        print(f"Not measured. {error}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"readings": [{"file": r.name, "x": r.x, "y": r.y} for r in readings],
                          "plate": result and result.to_dict()}, indent=2))
        return 0
    for r in readings:
        print(f"{r.name}: X {r.x:.1f}  Y {r.y:.1f}")
    if result:
        print(f"\nLength   {result.length_high_y:.1f} mm (high Y)   {result.length_low_y:.1f} mm (low Y)")
        print(f"Width    {result.width_left:.1f} mm (left)     {result.width_right:.1f} mm (right)")
        print(f"Rotation {result.rotation:.3f} degrees (the two edges differ by "
              f"{abs(result.edge_rotation_difference):.3f})")
        for name, angle in result.angles.items():
            print(f"Angle    {name.replace('_', ' '):<11}{angle:.2f} degrees")
        print(f"Diagonals differ by {abs(result.diagonal_difference):.1f} mm")
        for name, (x, y) in result.corners.items():
            print(f"Corner   {name.replace('_', ' '):<11}X {x:.1f}  Y {y:.1f}")
        how = ("Corners were found in the pictures, except those confirmed by a person."
               if a.px_per_mm else "Assumes each corner is exactly under the crosshair.")
        print(f"\n{how}\nAssumes the plate has not moved and the X/Y zero has not changed between "
              "pictures.\nCompare the X/Y above with the pictures before using them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
