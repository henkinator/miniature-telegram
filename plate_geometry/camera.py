"""Camera model: pixel <-> machine X/Y on a plane of known height.

Conventions
  * Millimetres and pixels; angles are radians inside the code.
  * Pixel (0, 0) is the CENTRE of the top-left pixel, u right, v down, taken in
    the raw picture (not lens-corrected, cropped or resized).
  * Heights are positive upwards from one fixed reference, e.g. the slat tops.
  * The machine position is the torch position the controller shows.
  * Lens distortion uses the OpenCV order k1, k2, p1, p2, k3. Fisheye lenses
    are not covered.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

# Parameters the calibration may estimate, in covariance order.
PARAMS = ("f", "cx", "cy", "k1", "tilt_x", "tilt_y", "rotation",
          "offset_x", "offset_y", "height")
# Step sizes for numerical derivatives.
STEPS = np.array([1e-2, 1e-2, 1e-2, 1e-6, 1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-2])


class GeometryError(ValueError):
    """The requested point cannot be computed from the given picture."""


def _rotation(tilt_x, tilt_y, rotation):
    ca, sa = np.cos(tilt_x), np.sin(tilt_x)
    cb, sb = np.cos(tilt_y), np.sin(tilt_y)
    cc, sc = np.cos(rotation), np.sin(rotation)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    # The last matrix points the camera straight down.
    return rx @ ry @ rz @ np.diag([1.0, -1.0, -1.0])


@dataclass
class CameraModel:
    image_size: tuple[int, int]      # width, height in pixels
    f: float                         # focal length in pixels
    cx: float
    cy: float
    offset_x: float                  # camera position minus torch position
    offset_y: float
    height: float                    # camera height above the reference, at Z = 0
    k1: float = 0.0
    tilt_x: float = 0.0
    tilt_y: float = 0.0
    rotation: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    aspect: float = 1.0              # fy / fx
    mirrored: bool = False           # machine X/Y is left-handed seen from above
    moves_with_z: bool = False       # camera goes up and down with the torch Z
    covariance: np.ndarray = field(default_factory=lambda: np.zeros((10, 10)))
    pixel_range: list | None = None  # [umin, vmin, umax, vmax] seen in calibration
    gap_range: list | None = None    # camera-to-surface distances seen in calibration

    @property
    def theta(self):
        return np.array([getattr(self, n) for n in PARAMS], float)

    def with_theta(self, theta):
        values = dict(self.__dict__)
        values.update(zip(PARAMS, map(float, theta)))
        return CameraModel(**values)

    def camera_z(self, machine):
        z = machine[:, 2] if self.moves_with_z else 0.0
        return self.height + z * np.ones(len(machine))

    # --- lens -----------------------------------------------------------
    def _distort(self, xy):
        x, y = xy[:, 0], xy[:, 1]
        r2 = x * x + y * y
        radial = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        return np.column_stack([
            x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x),
            y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y])

    def _undistort(self, xy):
        """Newton's method, checked by distorting the answer again."""
        out, step = xy.copy(), 1e-6
        for _ in range(30):
            err = self._distort(out) - xy
            if np.max(np.abs(err)) < 1e-12:
                break
            jx = (self._distort(out + [step, 0]) - self._distort(out - [step, 0])) / (2 * step)
            jy = (self._distort(out + [0, step]) - self._distort(out - [0, step])) / (2 * step)
            det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
            if not np.all(det > 1e-3):
                raise GeometryError("Lens correction fails for this pixel; it is "
                                    "outside what the lens model can describe.")
            out = out - np.column_stack([
                (jy[:, 1] * err[:, 0] - jy[:, 0] * err[:, 1]) / det,
                (jx[:, 0] * err[:, 1] - jx[:, 1] * err[:, 0]) / det])
        if not np.max(np.abs(self._distort(out) - xy)) < 1e-9:
            raise GeometryError("Lens correction did not converge for this pixel.")
        return out

    # --- projection -----------------------------------------------------
    def project(self, points, machine):
        """Machine points (N,3: x, y, surface height) -> raw pixels (N,2)."""
        points, machine = _rows(points, 3), _rows(machine, 3)
        d = points - np.column_stack([
            machine[:, 0] + self.offset_x, machine[:, 1] + self.offset_y,
            self.camera_z(machine)])
        if self.mirrored:
            d[:, 1] *= -1
        c = d @ _rotation(self.tilt_x, self.tilt_y, self.rotation).T
        if np.any(c[:, 2] <= 0):
            raise GeometryError("Point is not in front of the camera.")
        xy = self._distort(c[:, :2] / c[:, 2:])
        return xy * [self.f, self.f * self.aspect] + [self.cx, self.cy]

    def locate(self, pixels, machine, surface_height):
        """Raw pixels (N,2) -> machine X/Y (N,2) on a flat, level surface."""
        pixels, machine = _rows(pixels, 2), _rows(machine, 3)
        xy = self._undistort(
            (pixels - [self.cx, self.cy]) / [self.f, self.f * self.aspect])
        rays = (np.column_stack([xy, np.ones(len(xy))])
                @ _rotation(self.tilt_x, self.tilt_y, self.rotation))
        gap = self.camera_z(machine) - surface_height
        if np.any(gap <= 0):
            raise GeometryError("The surface is at or above the camera; "
                                "check height and thickness.")
        if np.any(rays[:, 2] >= -1e-6):
            raise GeometryError("This pixel does not look down at the surface.")
        d = rays[:, :2] * (gap / -rays[:, 2])[:, None]
        if self.mirrored:
            d[:, 1] *= -1
        return machine[:, :2] + [self.offset_x, self.offset_y] + d

    def mm_per_pixel(self, surface_height, z=0.0):
        """Scale at the picture centre."""
        gap = self.height + (z if self.moves_with_z else 0.0) - surface_height
        return gap / self.f

    # --- files ----------------------------------------------------------
    def save(self, path):
        data = dict(self.__dict__, covariance=self.covariance.tolist(),
                    covariance_order=list(PARAMS), format=1)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.pop("format", None) != 1 or data.pop("covariance_order") != list(PARAMS):
            raise ValueError(f"{path} is not a calibration file this version can read.")
        data["covariance"] = np.array(data["covariance"], float)
        data["image_size"] = tuple(data["image_size"])
        return cls(**data)


def _rows(values, width):
    a = np.atleast_2d(np.asarray(values, float))
    if a.ndim != 2 or a.shape[1] != width or not np.all(np.isfinite(a)):
        raise GeometryError(f"Expected rows of {width} finite numbers.")
    return a
