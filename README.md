# Explainable Lane Detector

A classical lane detector for dashcam video where every step can be inspected: Canny, a trapezoid region of interest, HoughLinesP, left/right split by slope, and smoothing over time. It also warns when the car drifts out of its lane.

![demo](demo.gif)

## Result

Both lanes detected in 100% of 521 frames, day and simulated night · smoothing cuts jitter from 2.55 to 0.57 px per frame

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/lane-detector
cd lane-detector
pip install -r requirements.txt
python main.py run samples/yellow.mp4 --out out.mp4
python main.py eval
```

## Files

| File | Purpose |
|---|---|
| `lane.py` | the detector |
| `main.py` | video, day/night evaluation, demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Two highway clips from [Udacity CarND](https://github.com/udacity/CarND-LaneLines-P1). Night is simulated by darkening, headlight fall-off and noise. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- "Detected" means a line was found on both sides; there are no hand-labelled lanes to score position against.
- Clean highway markings only: worn paint, sharp curves and heavy traffic on the Ring Road are untested.
- The offset in metres assumes a 3.7 m lane.

<!-- reflection -->

## What I learned

The region of interest removes lines that were never lanes, and smoothing removes the shaking in the ones that are. They fix different problems, so one cannot replace the other.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
