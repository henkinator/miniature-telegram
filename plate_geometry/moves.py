"""Simple calibration from jogging: one plate corner seen from a few positions.

Gives scale and camera angle without torch marks. Positions then mean "the
point under the reference pixel" (a crosshair, say), not the torch: the
camera-to-torch offset stays unknown. Side lengths, rotation and squareness do
not need that offset. Use corners near the reference pixel, on plates of
about the same thickness.
"""
from __future__ import annotations

import numpy as np

from .calibrate import CalibrationError, CalibrationResult, jacobian
from .camera import CameraModel


def calibrate_from_moves(views, image_size, reference_pixel, *, surface_height,
                         camera_gap, pixel_std, position_std, tilt_std_deg, k1_std):
    """Fit scale and rotation from CornerView pictures of ONE fixed corner.

    surface_height   height of the plate top in these pictures, mm
    camera_gap       (value, std) distance from camera to plate top, mm. It only
                     matters when a corner sits higher or lower than here.
    tilt_std_deg     how far from straight down the camera may look, degrees
    k1_std           how large the unmeasured lens distortion may be
    """
    views = list(views)
    gap, gap_std = camera_gap
    if len({v.corner for v in views}) != 1:
        raise CalibrationError("All pictures must show the same corner.")
    if not pixel_std > 0 or not gap > 0 or min(position_std, gap_std, tilt_std_deg, k1_std) < 0:
        raise CalibrationError("pixel_std and the camera distance must be positive; "
                               "the other values not negative.")
    ref = np.asarray(reference_pixel, float)
    p = np.array([(v.u, v.v) for v in views], float) - ref
    m = np.array([(v.machine_x, v.machine_y) for v in views], float)
    if not (np.isfinite(p).all() and np.isfinite(m).all()):
        raise CalibrationError("The calibration data has missing numbers.")
    moves = m - m.mean(0)
    if len(views) < 3 or np.linalg.svd(moves, compute_uv=False)[-1] < 5:
        raise CalibrationError("Take at least 3 pictures of the same corner: one, one after "
                               "a move in X, and one after a move in Y (20 mm or more).")

    # Pixel movement per mm of machine movement.
    a = np.linalg.lstsq(moves, p - p.mean(0), rcond=None)[0].T
    det = np.linalg.det(a)
    if abs(det) < 1e-9:
        raise CalibrationError("The corner does not follow the machine. Check the positions.")
    mirrored = bool(det > 0)
    sign = -1.0 if mirrored else 1.0

    # Same scale both ways: p = mean + c * (-X, sY) + d * (-sY, -X)
    x, y = moves[:, 0], sign * moves[:, 1]
    design = np.block([[-x[:, None], -y[:, None]], [y[:, None], -x[:, None]]])
    target = (p - p.mean(0)).T.ravel()
    c, d = np.linalg.lstsq(design, target, rcond=None)[0]
    scale, rotation = np.hypot(c, d), np.arctan2(d, c)
    res = (target - design @ [c, d]).reshape(2, -1).T
    px = np.hypot(pixel_std, position_std * scale)
    chi2 = np.sum(res ** 2) / px ** 2 / (2 * len(views) - 4)
    spread = px / np.sqrt(np.sum(moves ** 2)) * np.sqrt(max(1.0, chi2))

    # Express the camera so that the reference pixel always means offset zero.
    def theta(z):
        s, rot, tx, ty, g, k1 = z
        cam = CameraModel(tuple(image_size), s * g, *ref, 0.0, 0.0, surface_height + g,
                          k1=k1, tilt_x=tx, tilt_y=ty, rotation=rot, mirrored=mirrored)
        cam.offset_x, cam.offset_y = -cam.locate(ref, [0, 0, 0], surface_height)[0]
        return cam.theta

    z = np.array([scale, rotation, 0.0, 0.0, gap, 0.0])
    std = np.array([spread, spread / scale, *[np.radians(tilt_std_deg)] * 2, gap_std, k1_std])
    j = jacobian(theta, z, np.array([1e-5, 1e-6, 1e-5, 1e-5, 1e-2, 1e-5]))
    model = CameraModel(tuple(image_size), 1.0, *ref, 0.0, 0.0, 0.0,
                        mirrored=mirrored).with_theta(theta(z))
    model.covariance = (j * std ** 2) @ j.T
    q = p + ref
    model.pixel_range = [*np.minimum(q.min(0), ref).tolist(), *np.maximum(q.max(0), ref).tolist()]
    model.gap_range = [float(gap), float(gap)]
    warnings = []
    if chi2 > 4:
        warnings.append(f"The pictures fit {np.sqrt(chi2):.1f} times worse than expected. "
                        "Check the positions and the corner pixels.")
    return CalibrationResult(model, res, float(np.sqrt(np.mean(res ** 2))), warnings)
