---
name: run-plate-finder
description: Run, test or try the plate finder. Use to measure a plate (length, width, rotation, squareness, corners) from iMSNC camera screenshots, read the X/Y position in a capture, or check the plate_measure code.
---

# Run the plate finder

`plate_measure` reads the X/Y position from full-screen iMSNC camera captures and calculates
the plate. It only reads picture files. Paths below are from the repository root.

## Safety

iMSNC runs a real cutting machine. Never click or press keys in iMSNC or the virtual operator
panel, and never run anything on the control PC while a program may be cutting, unless the
operator has agreed to that exact step. Work on copies of the pictures, on another computer.
Never commit captures: they show the customer's work, and this repository is public.

## Setup

    pip install -r plate_measure/requirements.txt pytest

## Measure a plate

The operator saves one folder per plate, with the camera on ("Pointing device" screen), the
machine standing still and each plate corner **exactly under the green crosshair**:
`1 top left.png`, `2 top right.png`, `3 bottom right.png`, `4 bottom left.png`,
`5 top left again.png`. Top is high Y, left is low X. Use the whole screen and save as PNG.
Start point and rotation must not be set again between the first and the last picture.

    python3 -m plate_measure "path/to/folder"

Four picture files without the repeat also work, in any order. Add `--json` for data.
`--read-only` shows just the position in each picture:

    python3 -m plate_measure --read-only "path/to/capture.png"

Open every picture and compare its X/Y and its corner with the output before passing numbers
on.

### Find the corners in the pictures

With the separate `plate_vision` module on the Python path, the corner may sit anywhere within
25 mm of the crosshair. The scale is screen pixels per mm at the plate's top, measured on the
machine. It is not stored here:

    python3 -m plate_measure "path/to/folder" --px-per-mm SCALE

A picture without one clear corner stops the measurement. Show that picture to the operator. Only
if they say the corner is exactly under the crosshair, add `--under-crosshair "4 bottom left"`.
Never add it on your own.

## Test

    python3 -m pytest -q tests/test_plate_measure.py

The tests draw their own screens, so no real capture is needed.

## Gotchas

- Without `--px-per-mm`, a corner beside the crosshair gives a wrong plate without any warning.
- Snipping Tool saves 1919 x 1079, and the screen can be a pixel off between pictures. The
  reader measures from the crosshair, so never use fixed screen positions.
- Other screen sizes or a changed iMSNC layout are refused, not guessed.

## Troubleshooting

- `no green crosshair where the camera picture should be`: the camera is off, or the picture
  is not the full screen.
- `The repeat of the first corner is ... mm away`: the plate or the X/Y zero moved. Retake all five.
