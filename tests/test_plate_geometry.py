"""Simulated data only. Every camera value below is invented for the test and
says nothing about the real machine."""
import csv
import json

import numpy as np
import pytest

from plate_geometry import (CalibrationError, CameraModel, CornerView, GeometryError,
                            Shot, calibrate, calibrate_from_moves, measure_plate)
from plate_geometry.__main__ import main

SIZE = (1600, 1200)
NOISE = dict(pixel_std=0.3, position_std=0.05)


def camera(**kw):
    base = dict(image_size=SIZE, f=1500.0, cx=812.0, cy=590.0, offset_x=120.0,
                offset_y=-45.0, height=700.0, k1=-0.08, tilt_x=0.02, tilt_y=-0.015,
                rotation=0.05)
    return CameraModel(**(base | kw))


def views_at(cam, xy, height, pixels, z=0.0):
    """Machine positions that put the point xy at the wanted pixels."""
    start = np.tile([0.0, 0.0, z], (len(pixels), 1))
    return np.column_stack([xy - cam.locate(pixels, start, height), start[:, 2]])


def shots_for(cam, rng=None, heights=(10.0, 110.0), target_std=0.2, zs=(0.0,)):
    grid = np.array([(u, v) for u in (120, 800, 1480) for v in (100, 600, 1100)], float)
    out = []
    for n, h in enumerate(heights):
        xy = np.array([1000.0 + 50 * n, 800.0])
        for z in zs:
            stop = views_at(cam, xy, h, grid, z)
            uv, torch, shown = grid, xy, stop
            if rng is not None:
                uv = grid + rng.normal(0, NOISE["pixel_std"], grid.shape)
                torch = xy + (rng.normal(0, target_std, 2) if z == zs[0] else shift)
                shift = torch - xy
                shown = stop + np.pad(rng.normal(0, NOISE["position_std"], (9, 2)), ((0, 0), (0, 1)))
            out += [Shot(f"m{n}", *torch, h, s[0], s[1], *p, machine_z=s[2])
                    for s, p in zip(shown, uv)]
    return out


def rectangle(w=3000.0, h=1500.0, deg=2.0, at=(400.0, 300.0)):
    a = np.radians(deg)
    return np.array([(0, 0), (w, 0), (w, h), (0, h)]) @ [[np.cos(a), np.sin(a)],
                                                        [-np.sin(a), np.cos(a)]] + at


def corner_views(cam, corners, height, rng=None, pixel=(700.0, 500.0)):
    out = []
    for i, c in enumerate(corners):
        stop = views_at(cam, c, height, np.array([pixel]))[0]
        uv = np.array(pixel)
        if rng is not None:
            uv = uv + rng.normal(0, NOISE["pixel_std"], 2)
            stop[:2] += rng.normal(0, NOISE["position_std"], 2)
        out.append(CornerView("ABCD"[i], *uv, *stop))
    return out


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("rotation", [0.05, 1.6, -3.0])
def test_pixel_round_trip(mirrored, rotation):
    cam = camera(mirrored=mirrored, rotation=rotation, k2=0.02, p1=1e-3, p2=-5e-4)
    px = np.array([(0, 0), (1599, 1199), (812, 590), (30, 1100)], float)
    m = np.array([[10, 20, 0]] * 4, float)
    xy = cam.locate(px, m, 25.0)
    assert np.allclose(cam.project(np.column_stack([xy, [25.0] * 4]), m), px, atol=1e-6)


def test_hand_calculated_point():
    """Straight-down camera, 1000 mm up, f 1000 px: 1 mm per pixel, v down = -Y."""
    cam = CameraModel((101, 101), 1000, 50, 50, offset_x=100, offset_y=0, height=1000)
    assert np.allclose(cam.locate([60, 30], [500, 200, 0], 0), [[610, 220]])
    # Surface 500 mm higher: half the distance, half the scale.
    assert np.allclose(cam.locate([60, 30], [500, 200, 0], 500), [[605, 210]])


@pytest.mark.parametrize("kw", [
    {}, {"mirrored": True}, {"rotation": 1.6}, {"rotation": 3.1, "mirrored": True},
    {"k1": 0.1, "tilt_x": -0.06}])
def test_perfect_calibration_gives_right_positions(kw):
    cam = camera(**kw)
    r = calibrate(shots_for(cam), SIZE, pixel_std=0.01, target_std=0.01, position_std=0)
    assert r.model.mirrored == cam.mirrored and not r.warnings
    px = np.array([(200, 200), (1400, 1000), (800, 150)], float)
    m = np.zeros((3, 3))
    for h in (10, 50, 110):     # 50 mm was never photographed
        assert np.abs(r.model.locate(px, m, h) - cam.locate(px, m, h)).max() < 0.05


def test_camera_on_torch_z_can_use_one_mark():
    cam = camera(moves_with_z=True)
    r = calibrate(shots_for(cam, heights=(10.0,), zs=(0.0, 100.0)), SIZE, pixel_std=0.01,
                  target_std=0.01, position_std=0, moves_with_z=True)
    m = [[0, 0, 40.0]]
    assert np.allclose(r.model.locate([300, 900], m, 30), cam.locate([300, 900], m, 30), atol=.05)


@pytest.mark.parametrize("w,h", [(3000, 1500), (12020, 2500)])
def test_error_estimate_matches_actual_errors(w, h):
    """Repeat calibration + measurement with random noise: the stated standard
    deviations must match the real spread."""
    cam, truth, height = camera(), rectangle(w, h), 40.0
    z = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        model = calibrate(shots_for(cam, rng), SIZE, target_std=0.2, **NOISE).model
        h_err = rng.normal(0, 1.0)
        # Corners sit unevenly and are photographed in different parts of the picture.
        views = [corner_views(cam, truth, height + rng.normal(0, 2.0), rng, pixel=px)[i]
                 for i, px in enumerate([(300., 900.), (1300., 900.), (1300., 300.), (300., 300.)])]
        p = measure_plate(views, model, surface_height=height + h_err, surface_height_std=1.0,
                          corner_height_std=2.0, **NOISE)
        z.append(np.concatenate([
            ((p.corners - truth) / p.corner_std).ravel(),
            (p.sides - [w, h, w, h]) / p.sides_std,
            (p.angles - 90) / p.angles_std,
            [(p.rotation - 2) / p.rotation_std,
             p.diagonal_difference / p.diagonal_difference_std]]))
    rms = np.sqrt(np.mean(np.square(z), axis=0))
    assert np.all((rms > 0.7) & (rms < 1.35)), rms


def test_out_of_square_plate():
    cam = camera()
    c = rectangle(deg=-3.0)
    c[2] += [12, 0]
    p = measure_plate(corner_views(cam, c[[2, 0, 3, 1]], 20), cam, surface_height=20,
                      surface_height_std=0, corner_height_std=0, **NOISE)
    assert np.allclose(p.corners, c, atol=1e-6)        # sorted whatever the input order
    assert p.names == ["B", "D", "A", "C"]
    diag = np.linalg.norm(c[2] - c[0]) - np.linalg.norm(c[3] - c[1])
    assert p.diagonal_difference == pytest.approx(diag) and p.out_of_square > 0.3


@pytest.mark.parametrize("deg", [89.5, -89.5, 0.0, 45.0])
def test_rotation_range(deg):
    cam = camera()
    p = measure_plate(corner_views(cam, rectangle(deg=deg, at=(4000, 4000)), 20), cam,
                      surface_height=20, surface_height_std=0, corner_height_std=0, **NOISE)
    assert p.rotation == pytest.approx(deg, abs=1e-6)


def test_repeated_views():
    cam, c = camera(), rectangle()
    views = corner_views(cam, c, 20) + corner_views(cam, c[:1], 20, pixel=(1000.0, 800.0))
    kw = dict(surface_height=20, surface_height_std=0, corner_height_std=0, **NOISE)
    p = measure_plate(views, cam, **kw)
    assert p.corner_std[0, 0] < p.corner_std[1, 0] and not p.warnings
    bad = CornerView("A", 1000, 800, views[-1].machine_x + 3, views[-1].machine_y)
    assert "disagree" in measure_plate(views[:-1] + [bad], cam, **kw).warnings[0]


def test_bad_calibration_data_is_refused_or_flagged():
    cam = camera()
    kw = dict(target_std=0.2, **NOISE)
    with pytest.raises(CalibrationError, match="same distance"):
        calibrate(shots_for(cam, heights=(10.0,)), SIZE, **kw)
    good = shots_for(cam, np.random.default_rng(1))
    with pytest.raises(CalibrationError, match="At least 6"):
        calibrate(good[:5], SIZE, **kw)
    middle = [Shot(**{**s.__dict__, "u": 800 + i % 3, "v": 600 + i % 2})
              for i, s in enumerate(good)]
    with pytest.raises(CalibrationError, match="nearly the same place"):
        calibrate(middle, SIZE, **kw)
    typo = list(good)
    typo[6] = Shot(**{**good[6].__dict__, "machine_x": good[6].machine_x + 20})
    assert "picture 7 " in calibrate(typo, SIZE, **kw).warnings[0]
    assert not calibrate(good, SIZE, **kw).warnings


def test_one_height_with_measured_camera_height():
    cam = camera(tilt_x=0, tilt_y=0, cx=799.5, cy=599.5)
    r = calibrate(shots_for(cam, heights=(10.0,)), SIZE, pixel_std=.01, target_std=.01,
                  position_std=0, known={"height": (700.0, 5.0)})
    assert np.allclose(r.model.locate([300, 900], [0, 0, 0], 10),
                       cam.locate([300, 900], [0, 0, 0], 10), atol=.05)


def moves_for(cam, height, ref, rng=None):
    px = np.array([ref, ref - [90, 0], ref - [0, 80]], float)
    stop = views_at(cam, np.array([500.0, 900.0]), height, px)
    if rng is not None:
        px = px + rng.normal(0, 1.0, px.shape)
    return [CornerView("A", *p, *s) for p, s in zip(px, stop)]


MOVES = dict(camera_gap=(600.0, 100.0), position_std=0.05, tilt_std_deg=2.0, k1_std=0.1)


@pytest.mark.parametrize("mirrored", [False, True])
def test_calibration_from_moves(mirrored):
    ref = np.array([800.0, 600.0])
    cam = camera(mirrored=mirrored, tilt_x=0, tilt_y=0, k1=0, cx=800.0, cy=600.0)
    r = calibrate_from_moves(moves_for(cam, 20, ref), SIZE, ref, surface_height=20,
                             pixel_std=1.0, **MOVES)
    assert r.model.mirrored == mirrored and r.rms_px < 1e-6
    assert r.model.rotation == pytest.approx(cam.rotation)
    px = [[820, 640]]
    assert np.allclose(r.model.locate(px, [0, 0, 0], 20) + [120, -45],
                       cam.locate(px, [0, 0, 0], 20))
    with pytest.raises(CalibrationError, match="move in X"):
        calibrate_from_moves(moves_for(cam, 20, ref)[:2], SIZE, ref, surface_height=20,
                             pixel_std=1.0, **MOVES)


def test_error_estimate_after_calibration_from_moves():
    """Random cameras, so tilt, lens and distance really differ from the guess."""
    ref, truth, z = np.array([800.0, 600.0]), rectangle(12020, 2500), []
    for seed in range(150):
        rng = np.random.default_rng(seed)
        gap = rng.normal(600, 100)
        cam = camera(height=20 + gap, f=2.5 * gap, k1=rng.normal(0, 0.1), cx=800.0, cy=600.0,
                     tilt_x=rng.normal(0, np.radians(2)), tilt_y=rng.normal(0, np.radians(2)))
        model = calibrate_from_moves(moves_for(cam, 20, ref, rng), SIZE, ref,
                                     surface_height=20, pixel_std=1.0, **MOVES).model
        views = []
        for i, side in enumerate([(-40, 40), (40, 40), (40, -40), (-40, -40)]):
            v = corner_views(cam, truth, 20 + rng.normal(0, 3), pixel=tuple(ref + side))[i]
            views.append(CornerView(v.corner, v.u + rng.normal(), v.v + rng.normal(),
                                    v.machine_x, v.machine_y))
        p = measure_plate(views, model, surface_height=20, surface_height_std=0,
                          corner_height_std=3.0, pixel_std=1.0, position_std=0.05)
        z.append(np.concatenate([(p.sides - [12020, 2500, 12020, 2500]) / p.sides_std,
                                 (p.angles - 90) / p.angles_std,
                                 [(p.rotation - 2) / p.rotation_std]]))
    rms = np.sqrt(np.mean(np.square(z), axis=0))
    assert np.all((rms > 0.75) & (rms < 1.3)), rms


def test_impossible_measurements():
    cam, c = camera(), rectangle()
    kw = dict(surface_height_std=0, corner_height_std=0, **NOISE)
    with pytest.raises(GeometryError, match="above the camera"):
        measure_plate(corner_views(cam, c, 20), cam, surface_height=800, **kw)
    with pytest.raises(GeometryError, match="three"):
        measure_plate(corner_views(cam, c[:2], 20), cam, surface_height=20, **kw)
    dent = c.copy()
    dent[2] = c.mean(0) - 50
    with pytest.raises(GeometryError, match="convex"):
        measure_plate(corner_views(cam, dent, 20), cam, surface_height=20, **kw)


def test_command_line(tmp_path, capsys):
    cam, c = camera(), rectangle()
    def write(name, rows):
        with open(tmp_path / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].__dict__)
            w.writeheader()
            w.writerows(r.__dict__ for r in rows)
        return str(tmp_path / name)
    cal = str(tmp_path / "cal.json")
    std = ["--pixel-std", "0.3", "--position-std", "0.05"]
    assert main(["calibrate", write("s.csv", shots_for(cam)), "--out", cal, "--image-size",
                 "1600", "1200", "--target-std", "0.2", *std]) == 0
    capsys.readouterr()
    assert main(["measure", write("c.csv", corner_views(cam, c, 40)), "--calibration", cal,
                 "--surface-height", "40", "--surface-height-std", "1",
                 "--corner-height-std", "2", *std]) == 0
    assert np.allclose(json.loads(capsys.readouterr().out)["corners"], c, atol=0.3)
