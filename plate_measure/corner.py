"""Find the plate corner near the crosshair with plate_vision (a separate module)."""
from __future__ import annotations

from math import hypot

import numpy as np
from PIL import Image

from .screen import CROSS

VIEW = (20, 115, 1024, 866)   # camera picture on screen when the crosshair is at CROSS
MAX_DISTANCE = 25.0           # mm from the crosshair; anything further is not the aimed corner


class CornerNotFound(ValueError):
    """No corner that can be trusted. A person must look at the picture."""


def finder(px_per_mm, detect=None):
    """Return locate(path, reading) -> machine (x, y) for measure_folder.

    px_per_mm is the screen scale at the plate's top, measured on the machine. +X is
    right and +Y is up in the picture.
    """
    if not px_per_mm > 0:
        raise ValueError("The scale must be a positive number of pixels per mm.")
    if detect is None:
        try:
            from plate_vision.overlay import detect_on_screen as detect
        except ImportError:
            raise ValueError("Finding corners needs the plate_vision module.") from None

    def locate(path, reading):
        bgr = np.asarray(Image.open(path).convert("RGB"))[..., ::-1].copy()
        cx, cy = reading.cross
        sx, sy = cx - CROSS[0], cy - CROSS[1]
        view = (VIEW[0] + sx, VIEW[1] + sy, VIEW[2] + sx, VIEW[3] + sy)
        near = [((c.x - cx) / px_per_mm, (cy - c.y) / px_per_mm)
                for c in detect(bgr, view).corners]
        near = [p for p in near if hypot(*p) <= MAX_DISTANCE]
        if len(near) != 1:
            raise CornerNotFound(f"{reading.name}: " + ("more than one corner" if near else
                                 "no clear corner") + " near the crosshair")
        return reading.x + near[0][0], reading.y + near[0][1]
    return locate
