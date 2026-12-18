"""Usage:
  python main.py run samples/white.mp4 --out out.mp4
  python main.py eval      day versus simulated night on both sample clips
  python main.py demo      rebuild demo.gif
"""
import argparse

import cv2
import numpy as np

from lane import LaneDetector
from utils import caption, row, save_gif, save_results

CLIPS = ["samples/white.mp4", "samples/yellow.mp4"]


def frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f


def night(img, rng):
    """Darken, add headlight fall-off and sensor noise."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    beam = np.exp(-(((x - w / 2) / (0.45 * w)) ** 2 + ((y - 0.9 * h) / (0.35 * h)) ** 2))[..., None]
    return np.clip(255 * (img / 255.0) ** 1.8 * (0.12 + 0.5 * beam) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def evaluate():
    rng, out = np.random.default_rng(0), {}
    for mode in ("day", "night"):
        both = total = 0
        jr, js = [], []
        for clip in CLIPS:
            det, pr, ps = LaneDetector(), None, None
            for f in frames(clip):
                r = det.step(night(f, rng) if mode == "night" else f)
                h = f.shape[0]
                raw = [None if r["raw"][k] is None else r["raw"][k][0] * h + r["raw"][k][1] for k in ("left", "right")]
                sm = [None if r["lines"][k] is None else r["lines"][k][0] * h + r["lines"][k][1] for k in ("left", "right")]
                total += 1
                both += None not in raw
                if pr:
                    jr += [abs(a - b) for a, b in zip(raw, pr) if a is not None and b is not None]
                    js += [abs(a - b) for a, b in zip(sm, ps) if a is not None and b is not None]
                pr, ps = raw, sm
        out[mode] = {"frames": total, "both_lanes_detected_pct": round(100 * both / total, 1),
                     "jitter_raw_px": round(float(np.mean(jr)), 2), "jitter_smoothed_px": round(float(np.mean(js)), 2)}
    save_results(out)


def demo():
    rng, out = np.random.default_rng(0), []
    for clip, dark in ((CLIPS[0], False), (CLIPS[1], True)):
        det = LaneDetector()
        for i, f in enumerate(frames(clip)):
            f = night(f, rng) if dark else f
            r = det.step(f)
            if i % 5 == 0 and i < 110:
                out.append(row([caption(r["edges"], "Canny inside the ROI"), caption(det.draw(f, r), "Simulated night" if dark else "Day")], 260))
    save_gif(out, ms=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "eval", "demo"])
    ap.add_argument("video", nargs="?", default=CLIPS[0])
    ap.add_argument("--out", default="out.mp4")
    a = ap.parse_args()
    if a.cmd == "run":
        det, wr = LaneDetector(), None
        for f in frames(a.video):
            v = det.draw(f, det.step(f))
            wr = wr or cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (v.shape[1], v.shape[0]))
            wr.write(v)
        wr.release()
        print("wrote", a.out)
    else:
        evaluate() if a.cmd == "eval" else demo()
