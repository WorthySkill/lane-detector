"""Classical lane detector: every step can be inspected and explained."""
import cv2
import numpy as np

LANE_WIDTH_M = 3.7


class LaneDetector:
    def __init__(self, alpha=0.2, hold=8):
        self.alpha = alpha  # weight of the newest frame in the smoothing
        self.hold = hold    # frames a lost line is kept before it is dropped
        self.reset()

    def reset(self):
        self.lines = {"left": None, "right": None}
        self.miss = {"left": 0, "right": 0}

    @staticmethod
    def roi(shape):
        h, w = shape[:2]
        return np.int32([[[0.06 * w, 0.97 * h], [0.44 * w, 0.61 * h], [0.57 * w, 0.61 * h], [0.97 * w, 0.97 * h]]])

    def edges(self, img):
        # Max of the channels keeps yellow paint as bright as white paint.
        grey = cv2.GaussianBlur(img.max(axis=2), (5, 5), 0)
        med = np.median(grey[int(0.62 * grey.shape[0]):])
        hi = float(np.clip(0.9 * med, 40, 150))
        return cv2.Canny(grey, hi / 3, hi)

    def masked(self, e):
        m = np.zeros_like(e)
        cv2.fillPoly(m, self.roi(e.shape), 255)
        return e & m

    def segments(self, e):
        w = e.shape[1]
        s = cv2.HoughLinesP(e, 1, np.pi / 180, 18, minLineLength=int(0.02 * w), maxLineGap=int(0.09 * w))
        return np.zeros((0, 4), int) if s is None else np.asarray(s).reshape(-1, 4)

    def split(self, seg, w):
        """Slope sign and image side decide left or right; near-horizontal lines go."""
        sides = {"left": [], "right": []}
        for x1, y1, x2, y2 in seg:
            if y1 == y2:
                continue
            m = (x2 - x1) / (y2 - y1)  # dx/dy: stable for steep lines
            if not 0.4 < abs(m) < 2.6:
                continue
            side = "left" if m < 0 else "right"
            if (side == "left") == ((x1 + x2) / 2 < w * 0.53):
                sides[side].append((m, x1 - m * y1, np.hypot(x2 - x1, y2 - y1)))
        return sides

    def step(self, img):
        h, w = img.shape[:2]
        e = self.masked(self.edges(img))
        seg = self.segments(e)
        raw = {}
        for side, cand in self.split(seg, w).items():
            fit = None
            if cand:
                c = np.array(cand)
                base = c[:, 0] * h + c[:, 1]
                o = np.argsort(base)
                med = base[o][np.searchsorted(np.cumsum(c[o, 2]), c[:, 2].sum() / 2)]
                c = c[np.abs(base - med) < 0.06 * w]  # drop segments far from the weighted median
                if len(c):
                    fit = np.average(c[:, :2], axis=0, weights=c[:, 2])
            raw[side] = fit
            old = self.lines[side]
            if fit is not None:
                self.lines[side] = fit if old is None else (1 - self.alpha) * old + self.alpha * fit
                self.miss[side] = 0
            else:
                self.miss[side] += 1
                if self.miss[side] > self.hold:
                    self.lines[side] = None
        return {"edges": e, "segments": seg, "raw": raw, "lines": dict(self.lines), "offset_m": self.offset(h, w)}

    def offset(self, h, w):
        """Distance of the car from the lane centre, positive to the right."""
        l, r = self.lines["left"], self.lines["right"]
        if l is None or r is None:
            return None
        xl, xr = (m * h + b for m, b in (l, r))
        return float((w / 2 - (xl + xr) / 2) / (xr - xl) * LANE_WIDTH_M) if xr - xl > 0.2 * w else None

    def draw(self, img, res, warn=0.45):
        h, w = img.shape[:2]
        y0, y1 = int(0.63 * h), h - 1
        out, pts = img.copy(), {}
        for k, l in res["lines"].items():
            if l is not None:
                pts[k] = [(int(l[0] * y + l[1]), y) for y in (y1, y0)]
        off = res["offset_m"]
        bad = off is not None and abs(off) > warn
        if len(pts) == 2:
            lay = out.copy()
            cv2.fillPoly(lay, [np.int32(pts["left"] + pts["right"][::-1])], (40, 40, 230) if bad else (90, 200, 90))
            out = cv2.addWeighted(lay, 0.3, out, 0.7, 0)
        for p in pts.values():
            cv2.line(out, *p, (30, 200, 255), 5, cv2.LINE_AA)
        msg = "lane lost" if off is None else f"offset {off:+.2f} m" + ("  LANE DEPARTURE" if bad else "")
        cv2.rectangle(out, (0, 0), (w, 34), (30, 30, 30), -1)
        cv2.putText(out, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 90, 255) if bad else (255, 255, 255), 2, cv2.LINE_AA)
        return out
