"""Plate size, rotation and squareness from four corner positions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from math import atan2, degrees, hypot

MIN_SIDE = 200.0   # mm; closer readings are taken as the same corner seen twice


@dataclass(frozen=True)
class PlateResult:
    """mm and degrees. Corners: low = low Y, high = high Y, left = low X."""
    corners: dict[str, tuple[float, float]]
    length_low_y: float
    length_high_y: float
    width_left: float
    width_right: float
    rotation: float             # mean direction of the two long-X edges against X
    edge_rotation_difference: float
    angles: dict[str, float]
    diagonal_difference: float

    def to_dict(self):
        return asdict(self)


def measure(points) -> PlateResult:
    """points: four (x, y) in any order, for a plate turned less than 45 degrees."""
    points = [(float(x), float(y)) for x, y in points]
    if len(points) != 4:
        raise ValueError(f"Need exactly four corners, got {len(points)}.")
    for p, q in combinations(points, 2):
        if hypot(p[0] - q[0], p[1] - q[1]) < MIN_SIDE:
            raise ValueError(f"Two readings are closer than {MIN_SIDE:.0f} mm: {p} and {q}. "
                             "Use one picture per corner.")
    mx, my = (sum(p[i] for p in points) / 4 for i in (0, 1))
    c = {}
    for x, y in points:
        c[("low" if y < my else "high") + "_" + ("left" if x < mx else "right")] = (x, y)
    if len(c) != 4:
        raise ValueError("The four positions do not form a plate lying along X and Y.")
    ll, lr, hr, hl = (c[k] for k in ("low_left", "low_right", "high_right", "high_left"))

    def side(p, q):
        return hypot(q[0] - p[0], q[1] - p[1])

    def heading(p, q):
        return degrees(atan2(q[1] - p[1], q[0] - p[0]))

    low, high, left, right = heading(ll, lr), heading(hl, hr), heading(ll, hl), heading(lr, hr)
    return PlateResult(
        corners={"low_left": ll, "low_right": lr, "high_right": hr, "high_left": hl},
        length_low_y=side(ll, lr), length_high_y=side(hl, hr),
        width_left=side(ll, hl), width_right=side(lr, hr),
        rotation=(low + high) / 2, edge_rotation_difference=high - low,
        angles={"low_left": left - low, "low_right": 180 - right + low,
                "high_right": right - high, "high_left": 180 - left + high},
        diagonal_difference=side(ll, hr) - side(hl, lr))
