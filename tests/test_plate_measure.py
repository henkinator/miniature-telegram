"""Made-up screens only: real captures show the customer's work and stay out of this repository."""
import math

import numpy as np
import pytest
from PIL import Image

from plate_measure import FolderError, ScreenError, measure, measure_folder, read_capture
from plate_measure.__main__ import main
from plate_measure.corner import CornerNotFound, finder
from plate_measure.screen import SHAPES

BARS = [(1, -1, 16, 2), (16, 0, 19, 12), (16, 15, 19, 26), (1, 25, 16, 28),
        (-1, 15, 2, 26), (-1, 0, 2, 12), (1, 12, 16, 15)]


def screen(path, x, y, shift=0, cross=True):
    a = np.full((1079, 1919, 3), 245, np.uint8)
    a[112:867, 19 + shift:1025 + shift] = (110, 110, 90)
    if cross:
        a[488:493, 470 + shift:576 + shift] = (0, 132, 0)
        a[438:542, 521 + shift:524 + shift] = (0, 132, 0)
    shapes = {v: k for k, v in SHAPES.items()}
    for row, value in ((131, x), (168, y)):
        text = f"{value:.1f}".replace(".", "").rjust(6)
        for i, ch in enumerate(text):
            left = 1231 + shift - (5 - i) * 27
            for on, (x0, y0, x1, y1) in zip(shapes[ch], BARS):
                if on == "1":
                    a[row + y0:row + y1, left + x0:left + x1] = (75, 85, 110)
        a[row + 24:row + 27, 1224 + shift:1227 + shift] = (75, 85, 110)
    Image.fromarray(a).save(path)
    return path


def plate(length=6000, width=2000, deg=0.5, x0=300, y0=150):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    def at(u, v):
        return round(x0 + u * c - v * s, 1), round(y0 + u * s + v * c, 1)
    return {"1 top left": at(0, width), "2 top right": at(length, width),
            "3 bottom right": at(length, 0), "4 bottom left": at(0, 0),
            "5 top left again": at(0, width)}


def save(folder, points):
    for name, (x, y) in points.items():
        screen(folder / f"{name}.png", x, y)
    return folder


@pytest.mark.parametrize("x,y", [(0.0, 9.5), (1234.5, 6789.0), (12340.6, -78.9)])
@pytest.mark.parametrize("shift", [0, -1, 3])
def test_reads_position(tmp_path, x, y, shift):
    r = read_capture(screen(tmp_path / "a.png", x, y, shift))
    assert (r.x, r.y) == (x, y)


def test_refuses_other_pictures(tmp_path):
    with pytest.raises(ScreenError, match="crosshair"):
        read_capture(screen(tmp_path / "a.png", 1, 2, cross=False))
    Image.new("RGB", (800, 600)).save(tmp_path / "b.png")
    with pytest.raises(ScreenError, match="full-screen"):
        read_capture(tmp_path / "b.png")


def test_refuses_covered_digits(tmp_path):
    p = screen(tmp_path / "a.png", 1234.5, 2)
    a = np.array(Image.open(p))
    a[125:165, 1170:1190] = 0
    Image.fromarray(a).save(p)
    with pytest.raises(ScreenError, match="X position"):
        read_capture(p)


def test_folder_measures_plate(tmp_path):
    _, r = measure_folder(save(tmp_path, plate()))
    assert r.length_low_y == pytest.approx(6000, abs=.2)
    assert r.width_right == pytest.approx(2000, abs=.2)
    assert r.rotation == pytest.approx(.5, abs=.01)
    assert all(a == pytest.approx(90, abs=.02) for a in r.angles.values())


def test_out_of_square_sign():
    r = measure([(0, 0), (1000, 0), (1010, 1000), (0, 1000)])
    assert r.angles["low_right"] > 90 > r.angles["high_right"]
    assert sum(r.angles.values()) == pytest.approx(360)


def test_folder_refusals(tmp_path):
    points = plate()
    with pytest.raises(FolderError, match="Missing"):
        measure_folder(tmp_path)
    x, y = points["5 top left again"]
    save(tmp_path, {**points, "5 top left again": (x + 3, y)})
    with pytest.raises(FolderError, match="retake"):
        measure_folder(tmp_path)
    swapped = {**points, "3 bottom right": points["4 bottom left"],
               "4 bottom left": points["3 bottom right"]}
    save(tmp_path, swapped)
    with pytest.raises(FolderError, match="file names"):
        measure_folder(tmp_path)


def test_same_corner_twice_is_refused():
    with pytest.raises(ValueError, match="closer"):
        measure([(0, 0), (20, 0), (1000, 0), (1000, 1000)])


def test_locate_hook_replaces_crosshair_position(tmp_path):
    _, r = measure_folder(save(tmp_path, plate(deg=0)), locate=lambda path, c: (c.x + 5, c.y))
    assert r.corners["low_left"] == (305.0, 150.0)


def test_command_line(tmp_path, capsys):
    save(tmp_path, plate())
    assert main([str(tmp_path)]) == 0
    assert "Length" in capsys.readouterr().out
    assert main([str(tmp_path / "1 top left.png")]) == 2
    assert "Not measured" in capsys.readouterr().err


class Found:
    def __init__(self, *corners):
        self.corners = [type("C", (), {"x": x, "y": y})() for x, y in corners]


def test_found_corner_becomes_machine_position(tmp_path):
    p = screen(tmp_path / "a.png", 1000, 500, shift=-1)
    r = read_capture(p)
    at = finder(2.0, lambda im, box: Found((521 + 20, 490 + 10), (900, 800)))(p, r)
    assert at == (1010.0, 495.0)      # right is +X, down is -Y; the far one is ignored


@pytest.mark.parametrize("corners", [[], [(900, 800)], [(530, 490), (520, 480)]])
def test_unclear_corner_is_refused(tmp_path, corners):
    p = screen(tmp_path / "a.png", 1000, 500)
    with pytest.raises(CornerNotFound):
        finder(2.0, lambda im, box: Found(*corners))(p, read_capture(p))


def test_refused_picture_needs_a_person(tmp_path):
    save(tmp_path, plate())
    def locate(path, r):
        if path.stem == "4 bottom left":
            raise CornerNotFound(f"{r.name}: no clear corner")
        return r.x, r.y
    with pytest.raises(FolderError, match="4 bottom left.png"):
        measure_folder(tmp_path, locate)
    _, r = measure_folder(tmp_path, locate, confirmed=["4 bottom left"])
    assert r.length_low_y == pytest.approx(6000, abs=.2)
    with pytest.raises(FolderError, match="Unknown"):
        measure_folder(tmp_path, locate, confirmed=["bottom"])
