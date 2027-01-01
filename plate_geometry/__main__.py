"""Command line: python -m plate_geometry calibrate|measure --help"""
import argparse
import csv
import json
import sys
from dataclasses import fields

import numpy as np

from . import CameraModel, CornerView, Shot, calibrate, calibrate_from_moves, measure_plate


def _read(path, cls):
    text = {"target", "corner"}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    known = {f.name for f in fields(cls)}
    out = []
    for n, row in enumerate(rows, 2):
        try:
            out.append(cls(**{k: v if k in text else float(v)
                              for k, v in row.items() if k in known and v not in ("", None)}))
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path} line {n}: {e}") from e
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="plate_geometry")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate", help="calibration pictures (CSV) -> calibration file")
    c.add_argument("shots")
    c.add_argument("--out", required=True)
    c.add_argument("--image-size", type=int, nargs=2, required=True, metavar=("W", "H"))
    c.add_argument("--target-std", type=float, required=True, help="torch on mark, mm")
    c.add_argument("--camera-height", type=float, nargs=2, metavar=("MM", "STD"),
                   help="measured by hand; needed if all marks have the same height")
    c.add_argument("--camera-moves-with-z", action="store_true")
    j = sub.add_parser("calibrate-moves", help="one corner seen after small moves (CSV) "
                       "-> calibration file without torch offset")
    j.add_argument("views")
    j.add_argument("--out", required=True)
    j.add_argument("--image-size", type=int, nargs=2, required=True, metavar=("W", "H"))
    j.add_argument("--reference", type=float, nargs=2, required=True, metavar=("U", "V"),
                   help="pixel the positions refer to, such as the crosshair")
    j.add_argument("--surface-height", type=float, required=True, help="plate top, mm")
    j.add_argument("--camera-gap", type=float, nargs=2, required=True, metavar=("MM", "STD"),
                   help="camera to plate top")
    j.add_argument("--tilt-std", type=float, required=True, help="degrees")
    j.add_argument("--k1-std", type=float, required=True, help="possible lens distortion")
    m = sub.add_parser("measure", help="corner pictures (CSV) -> plate measurements (JSON)")
    m.add_argument("corners")
    m.add_argument("--calibration", required=True)
    m.add_argument("--surface-height", type=float, required=True, help="plate top, mm")
    m.add_argument("--surface-height-std", type=float, required=True,
                   help="error common to the whole plate, mm")
    m.add_argument("--corner-height-std", type=float, required=True,
                   help="unevenness from corner to corner, mm")
    for s in (c, j, m):
        s.add_argument("--pixel-std", type=float, required=True, help="pixels")
        s.add_argument("--position-std", type=float, required=True, help="mm")
    a = p.parse_args(argv)
    try:
        if a.command == "calibrate":
            r = calibrate(_read(a.shots, Shot), tuple(a.image_size), pixel_std=a.pixel_std,
                          target_std=a.target_std, position_std=a.position_std,
                          moves_with_z=a.camera_moves_with_z,
                          known={"height": tuple(a.camera_height)} if a.camera_height else None)
            r.model.save(a.out)
            print(f"Saved {a.out}. Average miss {r.rms_px:.2f} pixels.")
            for w in r.warnings:
                print("WARNING:", w)
        elif a.command == "calibrate-moves":
            r = calibrate_from_moves(
                _read(a.views, CornerView), a.image_size, a.reference,
                surface_height=a.surface_height, camera_gap=a.camera_gap,
                pixel_std=a.pixel_std, position_std=a.position_std,
                tilt_std_deg=a.tilt_std, k1_std=a.k1_std)
            r.model.save(a.out)
            print(f"Saved {a.out}. {1 / r.model.mm_per_pixel(a.surface_height):.3f} pixels per "
                  f"mm, camera turned {np.degrees(r.model.rotation):.2f} degrees.")
            for w in r.warnings:
                print("WARNING:", w)
        else:
            r = measure_plate(_read(a.corners, CornerView), CameraModel.load(a.calibration),
                              surface_height=a.surface_height,
                              surface_height_std=a.surface_height_std,
                              corner_height_std=a.corner_height_std,
                              pixel_std=a.pixel_std, position_std=a.position_std)
            print(json.dumps(r.to_dict(), indent=2))
    except (ValueError, OSError) as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
