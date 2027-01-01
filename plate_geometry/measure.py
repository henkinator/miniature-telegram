"""Combine corner pictures into plate measurements with error estimates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibrate import jacobian
from .camera import STEPS, GeometryError


@dataclass(frozen=True)
class CornerView:
    corner: str          # same name = same physical corner, seen again
    u: float             # raw picture pixel
    v: float
    machine_x: float     # machine position when the picture was taken
    machine_y: float
    machine_z: float = 0.0
    pixel_std: float | None = None   # overrides the common value


@dataclass
class PlateMeasurement:
    """Lengths in mm, angles in degrees. Every *_std is one standard deviation."""
    names: list[str]             # counter-clockwise in machine X/Y, lowest x+y first
    corners: np.ndarray          # (N,2)
    corner_std: np.ndarray       # (N,2)
    sides: np.ndarray            # side i runs from corner i to corner i+1
    sides_std: np.ndarray
    angles: np.ndarray           # inside angle at each corner
    angles_std: np.ndarray
    rotation: float              # longest side against machine X, -90 to 90
    rotation_std: float
    diagonal_difference: float | None      # four corners only
    diagonal_difference_std: float | None
    warnings: list[str]

    @property
    def out_of_square(self):
        """Largest deviation from 90 degrees (only meaningful for four corners)."""
        return float(np.max(np.abs(self.angles - 90))) if len(self.names) == 4 else None

    def to_dict(self):
        d = {k: v.tolist() if isinstance(v, np.ndarray) else v
             for k, v in self.__dict__.items()}
        d["out_of_square"] = self.out_of_square
        return d


def measure_plate(views, model, *, surface_height, surface_height_std,
                  corner_height_std, pixel_std, position_std):
    """Measure a convex plate from one or more views of each corner.

    surface_height is the plate TOP: support height plus thickness, from the
    same reference as in the calibration. surface_height_std is the
    error common to the whole plate (thickness, support height).
    corner_height_std is how much single corners may sit above or below that,
    from warping and uneven slats; it matters most on long plates.

    The error estimate covers corner detection, machine position, plate height
    and calibration. It does not cover errors in the machine's own axes or a
    corner wrongly detected.
    """
    views = list(views)
    names = list(dict.fromkeys(v.corner for v in views))
    if len(names) < 3:
        raise GeometryError("At least three different corners are needed.")
    if min(surface_height_std, corner_height_std, pixel_std, position_std) < 0:
        raise GeometryError("Standard deviations cannot be negative.")
    pixels = np.array([(v.u, v.v) for v in views], float)
    machine = np.array([(v.machine_x, v.machine_y, v.machine_z) for v in views], float)
    which = np.array([names.index(v.corner) for v in views])
    px_std = np.array([pixel_std if v.pixel_std is None else v.pixel_std for v in views])
    counts = np.bincount(which)
    average = (which == np.arange(len(names))[:, None]) / counts[:, None]

    points = model.locate(pixels, machine, surface_height)

    # Errors shared by every view: calibration and plate height.
    def shared(q):
        return model.with_theta(q[:-1]).locate(pixels, machine, q[-1])
    js = jacobian(shared, np.append(model.theta, surface_height), np.append(STEPS, 1e-2))
    cov_shared = np.zeros((11, 11))
    cov_shared[:10, :10] = model.covariance
    cov_shared[10, 10] = surface_height_std ** 2
    # Errors of each view on its own: detection and machine position.
    du = (model.locate(pixels + [.5, 0], machine, surface_height)
          - model.locate(pixels - [.5, 0], machine, surface_height))
    dv = (model.locate(pixels + [0, .5], machine, surface_height)
          - model.locate(pixels - [0, .5], machine, surface_height))
    own = np.zeros((2 * len(views),) * 2)
    for i in range(len(views)):
        j = np.column_stack([du[i], dv[i]]) * px_std[i]
        own[2*i:2*i+2, 2*i:2*i+2] = j @ j.T + np.eye(2) * position_std ** 2
    # Height error of each corner, common to all views of that corner.
    by_corner = np.repeat(which[:, None] == which, 2, 0).repeat(2, 1)
    own += by_corner * np.outer(js[:, 10], js[:, 10]) * corner_height_std ** 2
    cov_views = js @ cov_shared @ js.T + own

    warnings = _range_warnings(model, pixels, machine, surface_height)
    for i, j in zip(*np.triu_indices(len(views), 1)):
        if which[i] == which[j]:
            pick = np.zeros((2, 2 * len(views)))
            pick[:, 2*i:2*i+2], pick[:, 2*j:2*j+2] = np.eye(2), -np.eye(2)
            diff = points[i] - points[j]
            c = pick @ cov_views @ pick.T + 1e-12 * np.eye(2)
            if diff @ np.linalg.solve(c, diff) > 16:
                warnings.append(f"Two pictures of corner {names[which[i]]!r} disagree by "
                                f"{np.linalg.norm(diff):.2f} mm, more than expected.")

    combine = np.kron(average, np.eye(2))
    corners = average @ points
    cov = combine @ cov_views @ combine.T

    order = _order(corners)
    idx = np.ravel([(2 * i, 2 * i + 1) for i in order])
    corners, cov = corners[order], cov[np.ix_(idx, idx)]
    names = [names[i] for i in order]
    n = len(names)

    longest = int(np.argmax(_sides(corners)))
    def shape(x):
        return _shape(x.reshape(-1, 2), longest)
    values = shape(corners.ravel())
    j = jacobian(shape, corners.ravel(), np.full(2 * n, 1e-3))
    std = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", j, cov, j)))
    rotation = (values[2 * n] + 90) % 180 - 90
    return PlateMeasurement(
        names, corners, np.sqrt(np.diag(cov)).reshape(-1, 2),
        values[:n], std[:n], values[n:2*n], std[n:2*n],
        float(rotation), float(std[2 * n]),
        float(values[-1]) if n == 4 else None, float(std[-1]) if n == 4 else None,
        warnings)


def _sides(c):
    return np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)


def _shape(c, longest):
    """sides, inside angles, direction of the longest side, diagonal difference."""
    nxt, prv = np.roll(c, -1, 0) - c, np.roll(c, 1, 0) - c
    cross = nxt[:, 0] * prv[:, 1] - nxt[:, 1] * prv[:, 0]
    angles = np.degrees(np.arctan2(cross, np.sum(nxt * prv, axis=1)))
    direction = np.degrees(np.arctan2(nxt[longest, 1], nxt[longest, 0]))
    diag = ([np.linalg.norm(c[2] - c[0]) - np.linalg.norm(c[3] - c[1])]
            if len(c) == 4 else [])
    return np.concatenate([_sides(c), angles, [direction], diag])


def _order(corners):
    d = corners - corners.mean(0)
    order = np.argsort(np.arctan2(d[:, 1], d[:, 0]))
    c = corners[order]
    nxt, prv = np.roll(c, -1, 0) - c, np.roll(c, 1, 0) - c
    if np.any(nxt[:, 0] * prv[:, 1] - nxt[:, 1] * prv[:, 0] <= 0):
        raise GeometryError("The corners do not form a convex plate. A corner is "
                            "probably wrong, or the plate has an inside corner.")
    return np.roll(order, -int(np.argmin(c.sum(1))))


def _range_warnings(model, pixels, machine, surface_height):
    out = []
    if model.pixel_range is not None:
        lo, hi = np.array(model.pixel_range[:2]), np.array(model.pixel_range[2:])
        margin = 0.05 * np.array(model.image_size)
        if np.any((pixels < lo - margin) | (pixels > hi + margin)):
            out.append("A corner is nearer the picture edge than the calibration covered; "
                       "its error may be larger than stated.")
    if model.gap_range is not None:
        gap = model.camera_z(machine) - surface_height
        lo, hi = model.gap_range
        margin = 0.05 * hi
        if gap.min() < lo - margin or gap.max() > hi + margin:
            out.append("The plate height is outside what the calibration covered; "
                       "the error may be larger than stated.")
    return out
