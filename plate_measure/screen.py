"""Read the X/Y position and the crosshair from a full-screen iMSNC camera capture.

Works on the "Pointing device" screen at 1920x1080 (Snipping Tool saves 1919x1079).
Anything unexpected raises ScreenError: a wrong number is worse than none.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# Screen pixels for a capture whose crosshair centre is at CROSS. Everything is
# measured from the crosshair, since captures can be a pixel or so off.
CROSS = (522, 490)
MAX_SHIFT = 6
DIGIT_X0, DIGIT_Y0 = 1231, 131         # top left of the last digit, X row
PITCH, ROW = 27, 37                    # digit spacing; from the X row to the Y row
DIGITS = 6
# Sample points (dx, dy) in a digit for segments a b c d e f g
# a top, b upper right, c lower right, d bottom, e lower left, f upper left, g middle
SEGMENTS = [(8, 0), (17, 6), (17, 19), (8, 26), (0, 19), (0, 6), (8, 13)]
HOLES = [(8, 6), (8, 19)]               # always clear, unless something covers the digit
POINT = (-6, 25)                       # the decimal point, left of the last digit
SHAPES = {"1111110": "0", "0110000": "1", "1101101": "2", "1111001": "3", "0110011": "4",
          "1011011": "5", "1011111": "6", "1110000": "7", "1111111": "8", "1111011": "9",
          "0000000": " ", "0000001": "-"}


class ScreenError(ValueError):
    """The picture is not a capture this reader can trust."""


@dataclass(frozen=True)
class Reading:
    name: str
    x: float            # shown machine X, mm
    y: float
    cross: tuple[int, int]


def _crosshair(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    green = g - np.maximum(r, b) > 45
    cx, cy = CROSS
    box = green[cy - 80:cy + 80, cx - 80:cx + 80]
    if box.shape != (160, 160):
        raise ScreenError("too small to be a full-screen capture")
    cols, rows = box.sum(0), box.sum(1)
    if cols.max() < 80 or rows.max() < 80:
        raise ScreenError("no green crosshair where the camera picture should be")
    x = np.nonzero(cols > 0.8 * cols.max())[0].mean() + cx - 80
    y = np.nonzero(rows > 0.8 * rows.max())[0].mean() + cy - 80
    x, y = int(np.floor(x + .5)), int(np.floor(y + .5))
    if abs(x - cx) > MAX_SHIFT or abs(y - cy) > MAX_SHIFT:
        raise ScreenError("the crosshair is not in its usual place")
    return x, y


def _number(dark, x0, y0, label):
    def lit(x, y):
        return dark[y - 1:y + 2, x - 1:x + 2].sum() >= 4
    text = ""
    for i in range(DIGITS - 1, -1, -1):
        left = x0 - i * PITCH
        key = "".join("1" if lit(left + dx, y0 + dy) else "0" for dx, dy in SEGMENTS)
        if key not in SHAPES or any(lit(left + dx, y0 + dy) for dx, dy in HOLES):
            raise ScreenError(f"cannot read the {label} position")
        text += SHAPES[key]
    if not lit(x0 + POINT[0], y0 + POINT[1]):
        raise ScreenError(f"no decimal point in the {label} position")
    text = (text[:-1] + "." + text[-1]).lstrip()
    try:
        return float(text)
    except ValueError:
        raise ScreenError(f"cannot read the {label} position") from None


def read_capture(path) -> Reading:
    path = Path(path)
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
    except OSError as error:
        raise ScreenError(f"{path.name}: cannot open the picture ({error})") from None
    try:
        if not (1900 <= rgb.shape[1] <= 1940 and 1060 <= rgb.shape[0] <= 1100):
            raise ScreenError("not a 1920 x 1080 full-screen capture")
        cross = _crosshair(rgb)
        dark = rgb.mean(2) < 140
        x0, y0 = DIGIT_X0 + cross[0] - CROSS[0], DIGIT_Y0 + cross[1] - CROSS[1]
        return Reading(path.name, _number(dark, x0, y0, "X"),
                       _number(dark, x0, y0 + ROW, "Y"), cross)
    except ScreenError as error:
        raise ScreenError(f"{path.name}: {error}") from None
