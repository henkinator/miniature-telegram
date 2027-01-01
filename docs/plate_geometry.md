# plate_geometry

Turns corner pixels plus the machine position at each picture into corner
coordinates, side lengths, rotation and out-of-square, in mm, with an error
estimate. Needs Python 3.10+ and numpy. It never talks to the machine.

**Tested with simulated data only. Nothing here has been checked on the real machine.**

## Calibrate

    python -m plate_geometry calibrate shots.csv --out camera.json \
      --image-size W H --pixel-std PX --target-std MM --position-std MM

One CSV row per picture of a mark. `u,v` is the mark in the raw picture, with
(0, 0) at the centre of the top-left pixel and v pointing down:

    target,target_x,target_y,target_height,machine_x,machine_y,u,v

Use marks on two clearly different plate thicknesses, 9 pictures each (3 x 3
spread over the picture). With one thickness, add `--camera-height MM STD`.
If the camera moves with the torch Z, add a `machine_z` column and
`--camera-moves-with-z`.

### Without torch marks

    python -m plate_geometry calibrate-moves views.csv --out camera.json --image-size W H \
      --reference U V --surface-height MM --camera-gap MM STD --tilt-std DEG --k1-std K \
      --pixel-std PX --position-std MM

Uses pictures of one plate corner after small moves in X and in Y. Positions then
mean the point under the reference pixel (a crosshair), not the torch. That is
enough for side lengths, rotation and squareness of plates of about the same
thickness, with corners near the reference pixel.

## Measure

    python -m plate_geometry measure corners.csv --calibration camera.json \
      --surface-height MM --surface-height-std MM --corner-height-std MM \
      --pixel-std PX --position-std MM

One CSV row per corner picture: `corner,u,v,machine_x,machine_y` (and optionally
`machine_z`, `pixel_std`). Repeat a corner name to average several pictures.
`surface-height` is the plate top: support height plus thickness, from the same
reference as `target_height`. `surface-height-std` is the error common to the
whole plate; `corner-height-std` is how unevenly the corners may sit, which
matters most on long plates.

## Limits

- Flat, level, convex plates; no fisheye lens.
- All `*_std` values are one standard deviation and must be measured or judged
  on the real machine; there are no defaults.
- The estimate leaves out errors in the machine's own axes and wrongly detected
  corners.
- Positions are for the tool used to place the marks (plasma torch on Y1). The
  oxy-fuel head on Y2 has its own offset, which is not handled.

Tests: `python -m pytest`
