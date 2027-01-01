"""Estimate the camera model from pictures of marks at known machine positions.

One mark is photographed from many carriage positions, so no calibration board
is needed. The distance from camera to mark must differ between some shots;
otherwise lens zoom and camera height cannot be told apart and the scale would
be wrong on other plate thicknesses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import PARAMS, STEPS, CameraModel, GeometryError


class CalibrationError(ValueError):
    """The calibration data is not good enough; the message says what to do."""


@dataclass(frozen=True)
class Shot:
    target: str            # name of the mark
    target_x: float        # machine position with the torch on the mark
    target_y: float
    target_height: float   # height of the surface the mark is on
    machine_x: float       # machine position when the picture was taken
    machine_y: float
    u: float               # mark in the raw picture
    v: float
    machine_z: float = 0.0


@dataclass
class CalibrationResult:
    model: CameraModel
    residuals_px: np.ndarray   # (N,2) measured minus predicted
    rms_px: float
    warnings: list[str]


def calibrate(shots, image_size, *, pixel_std, target_std, position_std,
              moves_with_z=False, known=None, lens=None):
    """Fit the camera model.

    pixel_std     how precisely the mark is found in a picture, pixels
    target_std    how precisely the torch was placed on each mark, mm
    position_std  machine position uncertainty at each picture, mm
    known         {parameter: (value, std)} measured another way; std 0 fixes it.
                  Names are those in camera.PARAMS.
    lens          fixed k2, p1, p2, k3, aspect from a separate lens calibration
    """
    shots = list(shots)
    known = dict(known or {})
    if set(known) - set(PARAMS):
        raise CalibrationError(f"Unknown parameter: {sorted(set(known) - set(PARAMS))}")
    if not pixel_std > 0 or target_std < 0 or position_std < 0:
        raise CalibrationError("pixel_std must be positive; the others not negative.")
    if len(shots) < 6:
        raise CalibrationError("At least 6 pictures are needed (18 is recommended).")

    w, h = image_size
    pixels = np.array([(s.u, s.v) for s in shots], float)
    machine = np.array([(s.machine_x, s.machine_y, s.machine_z) for s in shots], float)
    marks = np.array([(s.target_x, s.target_y, s.target_height) for s in shots], float)
    if not all(np.all(np.isfinite(a)) for a in (pixels, machine, marks)):
        raise CalibrationError("The calibration data has missing numbers.")
    names = sorted({s.target for s in shots})
    which = np.array([names.index(s.target) for s in shots])
    for i, name in enumerate(names):
        if np.ptp(marks[which == i], axis=0).max() > 1e-9:
            raise CalibrationError(f"Mark {name!r} has more than one position or height.")
    span = np.ptp(pixels, axis=0) / [w, h]
    if span.min() < 0.3:
        raise CalibrationError("The mark is in nearly the same place in every picture. "
                               "Move the machine so it also appears near the edges.")

    rel = marks[:, 2] - (machine[:, 2] if moves_with_z else 0.0)
    if np.ptp(rel) < 1e-6 and "height" not in known:
        raise CalibrationError("All marks are at the same distance from the camera. Repeat "
                               "with a mark on a plate of clearly different thickness, or "
                               "give a measured camera height.")

    model = _first_guess(pixels, machine, marks, rel, image_size, known, lens, moves_with_z)
    theta0 = model.theta

    # Weak starting beliefs, used only where the pictures do not decide.
    prior = {"cx": ((w - 1) / 2, 0.03 * w), "cy": ((h - 1) / 2, 0.03 * h),
             "k1": (0.0, 0.5), "tilt_x": (0.0, np.radians(10)),
             "tilt_y": (0.0, np.radians(10))}
    prior.update(known)
    fixed = {n for n, (_, std) in known.items() if std == 0}
    free = np.array([i for i, n in enumerate(PARAMS) if n not in fixed])
    beliefs = [(i, *prior[PARAMS[i]]) for i in free if PARAMS[i] in prior]

    # A misplaced torch shifts every picture of that mark together, so each
    # mark gets its own small unknown shift, limited by target_std.
    n_shift = 2 * len(names) if target_std > 0 else 0
    px_std = np.hypot(pixel_std, position_std * model.f / _gaps(model, marks, machine))

    def split(x):
        theta = theta0.copy()
        theta[free] = x[:len(free)]
        return theta, x[len(free):].reshape(-1, 2)

    def pixel_residuals(x):
        theta, shift = split(x)
        points = marks.copy()
        if n_shift:
            points[:, :2] += shift[which]
        return pixels - model.with_theta(theta).project(points, machine)

    def cost_vector(x):
        return np.concatenate([
            (pixel_residuals(x) / px_std[:, None]).ravel(),
            [(x[np.searchsorted(free, i)] - m) / s for i, m, s in beliefs],
            x[len(free):] / target_std if n_shift else []])

    x0 = np.concatenate([theta0[free], np.zeros(n_shift)])
    steps = np.concatenate([STEPS[free], np.full(n_shift, 1e-3)])
    try:
        x, jac = _least_squares(cost_vector, x0, steps)
    except (GeometryError, np.linalg.LinAlgError) as e:
        raise CalibrationError(f"No camera position explains these pictures: {e}") from e

    scale = np.linalg.norm(jac, axis=0)
    if np.linalg.cond(jac / scale) > 1e9:
        raise CalibrationError("The pictures do not decide all camera values. Use more "
                               "positions and a larger height difference.")
    res = pixel_residuals(x)
    z = res / px_std[:, None]
    dof = max(1, z.size + len(beliefs) - len(free))
    chi2 = float(np.sum(cost_vector(x) ** 2)) / dof
    cov = np.linalg.inv((jac / scale).T @ (jac / scale)) / np.outer(scale, scale)
    cov *= max(1.0, chi2)      # worse fit than claimed -> larger uncertainty

    full = np.zeros((len(PARAMS), len(PARAMS)))
    full[np.ix_(free, free)] = cov[:len(free), :len(free)]
    model = model.with_theta(split(x)[0])
    model.covariance = full
    model.pixel_range = [*pixels.min(0).tolist(), *pixels.max(0).tolist()]
    gaps = _gaps(model, marks, machine)
    model.gap_range = [float(gaps.min()), float(gaps.max())]

    warnings = []
    if chi2 > 2.5:
        worst = int(np.argmax(np.linalg.norm(z, axis=1)))
        warnings.append(
            f"The pictures fit {np.sqrt(chi2):.1f} times worse than expected. Check picture "
            f"{worst + 1} (mark {shots[worst].target!r}) first: wrong number or wrong mark?")
    if model.covariance[9, 9] ** 0.5 > 0.05 * gaps.mean():
        warnings.append("Camera height is poorly known. Use a larger thickness difference "
                        "or measure the height by hand.")
    return CalibrationResult(model, res, float(np.sqrt(np.mean(res ** 2))), warnings)


def _gaps(model, marks, machine):
    return model.camera_z(machine) - marks[:, 2]


def _first_guess(pixels, machine, marks, rel, image_size, known, lens, moves_with_z):
    """Straight-down camera without lens distortion, by linear least squares."""
    w, h = image_size
    value = {n: v for n, (v, _) in known.items()}
    lens = dict(lens or {})
    cx, cy = value.get("cx", (w - 1) / 2), value.get("cy", (h - 1) / 2)
    p = pixels - [cx, cy]
    p[:, 1] /= lens.get("aspect", 1.0)
    d = marks[:, :2] - machine[:, :2]

    # d = offset + A(gap) p, where A is linear in the relative height.
    r = rel - rel.mean()
    spread = np.ptp(rel) > 1e-6
    cols = [np.ones(len(p)), p[:, 0], p[:, 1]]
    if spread:
        cols += [p[:, 0] * r, p[:, 1] * r]
    sol, _, rank, _ = np.linalg.lstsq(np.column_stack(cols), d, rcond=None)
    if rank < len(cols):
        raise CalibrationError("The mark positions in the pictures lie on a line. "
                               "Move the machine in both X and Y.")
    a = sol[1:3].T
    det = np.linalg.det(a)
    if abs(det) < 1e-12:
        raise CalibrationError("The mark does not move in the picture when the machine "
                               "moves. Check the positions.")
    mirrored = bool(det > 0)          # v points down, so a normal view has det < 0
    mm_px = np.sqrt(abs(det))
    if "height" in value:
        height = value["height"]
    else:
        slope = np.sum(a * sol[3:5].T) / np.sum(a * a)   # = -1 / (height - mean rel)
        height = rel.mean() - 1 / slope if slope < 0 else np.nan
        # Noise can make this useless; start with a typical view angle instead.
        guess = mm_px * w
        if not rel.max() < height < rel.mean() + 20 * guess:
            height = max(rel.mean() + guess, rel.max() + 0.5 * guess)
    f = value.get("f", (height - rel.mean()) / mm_px)
    sign = -1.0 if mirrored else 1.0
    rotation = np.arctan2(-sign * a[1, 0], a[0, 0])
    guess = dict(f=f, cx=cx, cy=cy, rotation=rotation, offset_x=sol[0, 0],
                 offset_y=sol[0, 1], height=height)
    guess.update(value)
    return CameraModel(image_size=(w, h), mirrored=mirrored, moves_with_z=moves_with_z,
                       **guess, **lens)


def jacobian(fun, x, steps):
    cols = []
    for i, s in enumerate(steps):
        e = np.zeros_like(x)
        e[i] = s
        cols.append((np.ravel(fun(x + e)) - np.ravel(fun(x - e))) / (2 * s))
    return np.column_stack(cols)


def _least_squares(fun, x, steps):
    """Levenberg-Marquardt with a numerical Jacobian."""
    r, damp = fun(x), 1e-3
    for _ in range(200):
        j = jacobian(fun, x, steps)
        scale = np.linalg.norm(j, axis=0)
        if np.any(scale == 0):
            raise np.linalg.LinAlgError("a value has no effect on the pictures")
        js = j / scale
        normal, grad = js.T @ js, js.T @ r
        # Done when even a full undamped step would not improve the fit.
        if grad @ np.linalg.lstsq(normal, grad, rcond=None)[0] < 1e-7 * (1 + r @ r):
            return x, j
        while True:
            dx = -np.linalg.solve(normal + damp * np.eye(len(x)), grad) / scale
            try:
                new = fun(x + dx)
                better = np.sum(new ** 2) <= np.sum(r ** 2)
            except GeometryError:
                better = False
            if better:
                break
            damp *= 10
            if damp > 1e12:
                raise np.linalg.LinAlgError("the fit got stuck")
        x, r, damp = x + dx, new, max(damp / 10, 1e-12)
    raise np.linalg.LinAlgError("the fit did not settle")
