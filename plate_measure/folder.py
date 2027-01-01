"""One folder per plate: four corners plus a repeat of the first to show nothing moved."""
from __future__ import annotations

from math import hypot
from pathlib import Path

from .geometry import measure
from .screen import read_capture

CORNERS = {"1 top left": "high_left", "2 top right": "high_right",
           "3 bottom right": "low_right", "4 bottom left": "low_left"}
REPEAT = "5 top left again"
NAMES = [f"'{n}.png'" for n in (*CORNERS, REPEAT)]
MAX_DRIFT = 1.0     # mm between the first picture and its repeat


class FolderError(ValueError):
    """The set of captures cannot be trusted as one plate."""


def measure_folder(folder, locate=None):
    """Return (readings, PlateResult). Top is high Y, left is low X.

    locate(path, reading) may return the corner's machine (x, y), for captures where
    the corner is not under the crosshair (a corner finder, an automatic scan). Without
    it the shown X/Y is the corner.
    """
    folder = Path(folder)
    missing = [n for n in (*CORNERS, REPEAT) if not (folder / f"{n}.png").is_file()]
    if missing:
        raise FolderError("Missing in the folder: " + ", ".join(f"{n}.png" for n in missing))
    readings, points = [], {}
    for name in (*CORNERS, REPEAT):
        path = folder / f"{name}.png"
        r = read_capture(path)
        readings.append(r)
        points[name] = locate(path, r) if locate else (r.x, r.y)
    (x0, y0), (x1, y1) = points["1 top left"], points[REPEAT]
    drift = hypot(x1 - x0, y1 - y0)
    if drift > MAX_DRIFT:
        raise FolderError(f"The repeat of the first corner is {drift:.1f} mm away from the first "
                          "picture. The plate or the X/Y zero may have moved: retake all five.")
    result = measure([points[n] for n in CORNERS])
    for name, corner in CORNERS.items():
        if result.corners[corner] != tuple(map(float, points[name])):
            raise FolderError(f"{name}.png does not show that corner. Check the file names.")
    return readings, result
