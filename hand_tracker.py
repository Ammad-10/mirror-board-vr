"""
Mirror Board VR — Hand Tracker  (Gesture Recognizer Edition)
==============================================================
Uses **MediaPipe Gesture Recognizer** — a whole-hand ML model that:

  1. Detects the hand in the frame
  2. Extracts 21 3D landmarks
  3. Feeds the full hand pose through a trained gesture-embedding network
  4. Outputs a holistic gesture classification:
       Closed_Fist · Open_Palm · Pointing_Up · Victory
       Thumb_Up · Thumb_Down · ILoveYou · None

This is fundamentally different from the old Hand Landmarker approach
which only gave landmarks and required brittle manual finger-up rules.
Now the ML model analyzes the *entire hand shape* before deciding.

On top of the ML gesture, we still compute fine-grained distances
(pinch, marker-hold, thumb-middle) for gestures the built-in model
doesn't cover (DRAW, SELECT, PLACE).

Architecture
────────────
  Camera frame
       │
       ▼
  Gesture Recognizer  ──→  ML gesture label  (whole-hand)
       │                        +
       ▼                   confidence score
  21 landmarks (raw)
       │
       ├──→  One Euro Filter  ──→  smooth pixel coords  (drawing)
       │
       └──→  raw pixel coords + distances  (gesture classification)
"""

from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python.vision.gesture_recognizer import (
    GestureRecognizer,
    GestureRecognizerOptions,
)
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.core.base_options import BaseOptions

import config

_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "assets", "gesture_recognizer.task"
)


# ============================================================
# One Euro Filter  —  jitter-free, low-latency smoothing
# ============================================================

class _LowPassFilter:
    __slots__ = ("_y", "_s", "_initialized")

    def __init__(self):
        self._y = 0.0
        self._s = 0.0
        self._initialized = False

    def __call__(self, value: float, alpha: float) -> float:
        if not self._initialized:
            self._s = value
            self._initialized = True
        else:
            self._s = alpha * value + (1.0 - alpha) * self._s
        self._y = value
        return self._s


class OneEuroFilter:
    """http://cristal.univ-lille.fr/~casiez/1euro/"""

    def __init__(
        self,
        min_cutoff: float = config.OEF_MIN_CUTOFF,
        beta: float = config.OEF_BETA,
        d_cutoff: float = config.OEF_D_CUTOFF,
    ):
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x = _LowPassFilter()
        self._dx = _LowPassFilter()
        self._last_time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def __call__(self, x: float, t: float | None = None) -> float:
        now = t if t is not None else time.perf_counter()
        if self._last_time is None:
            dt = 1.0 / 30.0
        else:
            dt = max(now - self._last_time, 1e-6)
        self._last_time = now

        prev = self._x._s if self._x._initialized else x
        dx = (x - prev) / dt
        edx = self._dx(dx, self._alpha(self._d_cutoff, dt))

        cutoff = self._min_cutoff + self._beta * abs(edx)
        return self._x(x, self._alpha(cutoff, dt))

    def reset(self):
        self._x = _LowPassFilter()
        self._dx = _LowPassFilter()
        self._last_time = None


# ============================================================
# Hand Tracker  (Gesture Recognizer)
# ============================================================

class HandTracker:
    """Detects a single hand via ML Gesture Recognizer.

    Exposes:
      * ml_gesture      — whole-hand ML classification string
      * ml_confidence   — confidence score [0..1]
      * pixel_lms       — 21 filtered (smooth) pixel landmarks
      * raw_pixel_lms   — 21 raw pixel landmarks
      * fingers_up()    — rule-based finger state (fallback)
      * Various distance / midpoint helpers
    """

    TIP_IDS = [4, 8, 12, 16, 20]
    PIP_IDS = [3, 6, 10, 14, 18]

    def __init__(self):
        opts = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self.recognizer = GestureRecognizer.create_from_options(opts)

        # Landmarks
        self.landmarks = None
        self.pixel_lms:     list[tuple[int, int]] | None = None   # filtered
        self.raw_pixel_lms: list[tuple[int, int]] | None = None   # raw

        # ML gesture output
        self.ml_gesture:    str   = "None"
        self.ml_confidence: float = 0.0

        self.handedness: str = "Right"
        self._ts_ms = 0

        # Per-landmark One Euro Filters (21 × 2 axes)
        self._oef_x: list[OneEuroFilter] = [OneEuroFilter() for _ in range(21)]
        self._oef_y: list[OneEuroFilter] = [OneEuroFilter() for _ in range(21)]

        # Velocity tracking
        self._prev_palm: tuple[int, int] | None = None
        self._velocity: tuple[float, float] = (0.0, 0.0)
        self._speed: float = 0.0

    # ── Detection ──────────────────────────────────────────

    def process(self, frame: np.ndarray) -> bool:
        """Run gesture recognition on a BGR frame. Returns True if hand found."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms += 33
        result = self.recognizer.recognize_for_video(mp_img, self._ts_ms)

        # ── ML gesture ──
        if result.gestures and len(result.gestures) > 0:
            top = result.gestures[0][0]
            self.ml_gesture    = top.category_name
            self.ml_confidence = top.score
        else:
            self.ml_gesture    = "None"
            self.ml_confidence = 0.0

        # ── Landmarks ──
        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            raw_lms = result.hand_landmarks[0]
            self.landmarks = raw_lms

            # Handedness (flipped because frame is mirrored)
            if result.handedness and len(result.handedness) > 0:
                label = result.handedness[0][0].category_name
                self.handedness = "Left" if label == "Right" else "Right"
            else:
                self.handedness = "Right"

            h, w = frame.shape[:2]
            now = time.perf_counter()
            raw:      list[tuple[int, int]] = []
            filtered: list[tuple[int, int]] = []
            for i, lm in enumerate(raw_lms):
                rx = lm.x * w
                ry = lm.y * h
                raw.append((int(rx), int(ry)))
                sx = self._oef_x[i](rx, now)
                sy = self._oef_y[i](ry, now)
                filtered.append((int(sx), int(sy)))
            self.raw_pixel_lms = raw
            self.pixel_lms     = filtered

            # Velocity tracking
            palm = (
                sum(filtered[i][0] for i in (0, 5, 9, 13, 17)) // 5,
                sum(filtered[i][1] for i in (0, 5, 9, 13, 17)) // 5,
            )
            if self._prev_palm is not None:
                vx = float(palm[0] - self._prev_palm[0])
                vy = float(palm[1] - self._prev_palm[1])
                a = config.VELOCITY_SMOOTHING
                self._velocity = (
                    a * vx + (1 - a) * self._velocity[0],
                    a * vy + (1 - a) * self._velocity[1],
                )
                self._speed = math.sqrt(
                    self._velocity[0] ** 2 + self._velocity[1] ** 2
                )
            self._prev_palm = palm

            return True

        self.landmarks     = None
        self.pixel_lms     = None
        self.raw_pixel_lms = None
        return False

    # ── Finger state (rule fallback) ───────────────────────

    def fingers_up(self) -> list[int]:
        """[thumb, index, middle, ring, pinky] as 0/1.
        Uses RAW landmarks for instant gesture response.
        """
        lms = self.raw_pixel_lms
        if lms is None:
            return [0, 0, 0, 0, 0]

        out: list[int] = []
        # Thumb (horizontal comparison)
        tip = lms[self.TIP_IDS[0]]
        ip  = lms[self.PIP_IDS[0]]
        if self.handedness == "Right":
            out.append(1 if tip[0] < ip[0] else 0)
        else:
            out.append(1 if tip[0] > ip[0] else 0)

        # Other four (vertical)
        for i in range(1, 5):
            tip_pt = lms[self.TIP_IDS[i]]
            pip_pt = lms[self.PIP_IDS[i]]
            out.append(1 if tip_pt[1] < pip_pt[1] else 0)
        return out

    # ── Geometry helpers ───────────────────────────────────

    def fingertip(self, idx: int = 1) -> tuple[int, int] | None:
        """Pixel position of a fingertip. 0=thumb 1=index … 4=pinky."""
        if self.pixel_lms is None:
            return None
        return self.pixel_lms[self.TIP_IDS[idx]]

    def thumb_index_dist(self) -> float:
        """Euclidean px distance thumb-tip ↔ index-tip (RAW)."""
        if self.raw_pixel_lms is None:
            return float("inf")
        t = np.array(self.raw_pixel_lms[4], dtype=np.float64)
        i = np.array(self.raw_pixel_lms[8], dtype=np.float64)
        return float(np.linalg.norm(t - i))

    def thumb_index_mid(self) -> tuple[int, int] | None:
        """Midpoint thumb-tip ↔ index-tip (FILTERED — smooth draw point)."""
        if self.pixel_lms is None:
            return None
        tx, ty = self.pixel_lms[4]
        ix, iy = self.pixel_lms[8]
        return ((tx + ix) // 2, (ty + iy) // 2)

    def thumb_middle_dist(self) -> float:
        """Euclidean px distance thumb-tip ↔ middle-tip (RAW)."""
        if self.raw_pixel_lms is None:
            return float("inf")
        t = np.array(self.raw_pixel_lms[4], dtype=np.float64)
        m = np.array(self.raw_pixel_lms[12], dtype=np.float64)
        return float(np.linalg.norm(t - m))

    def thumb_middle_mid(self) -> tuple[int, int] | None:
        """Midpoint thumb-tip ↔ middle-tip (FILTERED — smooth place point)."""
        if self.pixel_lms is None:
            return None
        tx, ty = self.pixel_lms[4]
        mx, my = self.pixel_lms[12]
        return ((tx + mx) // 2, (ty + my) // 2)

    def palm_center(self) -> tuple[int, int] | None:
        """Average of wrist + MCP joints (FILTERED)."""
        if self.pixel_lms is None:
            return None
        pts = [self.pixel_lms[i] for i in (0, 5, 9, 13, 17)]
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        return (cx, cy)

    # ── Advanced gesture data ──────────────────────────────

    def finger_curl_values(self) -> list[float]:
        """Return [thumb, index, mid, ring, pinky] as 0.0 (straight) to 1.0 (curled).

        Uses the ratio of tip-to-base distance vs base-to-wrist distance
        to estimate how much each finger is curled.
        """
        lms = self.raw_pixel_lms
        if lms is None:
            return [0.0] * 5

        wrist = np.array(lms[0], dtype=np.float64)
        finger_def = [
            (4, 2),    # thumb:  tip -> CMC
            (8, 5),    # index:  tip -> MCP
            (12, 9),   # middle: tip -> MCP
            (16, 13),  # ring:   tip -> MCP
            (20, 17),  # pinky:  tip -> MCP
        ]
        curls: list[float] = []
        for tip_i, base_i in finger_def:
            tip  = np.array(lms[tip_i],  dtype=np.float64)
            base = np.array(lms[base_i], dtype=np.float64)
            td = float(np.linalg.norm(tip - base))
            bd = float(np.linalg.norm(base - wrist))
            if bd < 1e-6:
                curls.append(0.0)
                continue
            ratio = td / bd
            curl = 1.0 - min(1.0, max(0.0, (ratio - 0.3) / 1.2))
            curls.append(round(curl, 3))
        return curls

    def pinch_strength(self) -> float:
        """Continuous pinch value: 0.0 (open hand) to 1.0 (tips touching)."""
        d = self.thumb_index_dist()
        if d >= config.PINCH_OPEN_DISTANCE:
            return 0.0
        if d <= 5.0:
            return 1.0
        return round(1.0 - (d - 5.0) / (config.PINCH_OPEN_DISTANCE - 5.0), 3)

    def hand_velocity(self) -> tuple[float, float]:
        """Smoothed (vx, vy) in pixels/frame."""
        return self._velocity

    def hand_speed(self) -> float:
        """Scalar hand speed in pixels/frame."""
        return self._speed

    def palm_facing_camera(self) -> bool:
        """True if the palm faces the camera (z of fingertips < z of wrist)."""
        if self.landmarks is None:
            return True
        wrist_z = self.landmarks[0].z
        tips_z = np.mean([self.landmarks[i].z for i in (8, 12, 16, 20)])
        return float(tips_z) < wrist_z

    def z_depth(self) -> float:
        """Estimated hand depth (average z). Higher -> closer to camera."""
        if self.landmarks is None:
            return 0.0
        return -float(np.mean([lm.z for lm in self.landmarks]))

    # ── Normalized landmarks (for future ML classifiers) ───

    def normalized_landmarks(self) -> np.ndarray | None:
        """Return 21×3 array of normalised landmarks (wrist-centred, scale-invariant).
        Useful for feeding into custom classifiers.
        """
        if self.landmarks is None:
            return None
        raw = np.array([(lm.x, lm.y, lm.z) for lm in self.landmarks],
                       dtype=np.float32)
        # Centre on wrist
        wrist = raw[0]
        centred = raw - wrist
        # Scale so max distance from wrist = 1.0
        dists = np.linalg.norm(centred, axis=1)
        max_d = np.max(dists)
        if max_d > 1e-6:
            centred /= max_d
        return centred

    # ── Debug visualisation ────────────────────────────────

    def draw_skeleton(self, frame: np.ndarray) -> None:
        if self.pixel_lms is None:
            return
        conns = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        for a, b in conns:
            cv2.line(frame, self.pixel_lms[a], self.pixel_lms[b],
                     (0, 255, 80), 2, cv2.LINE_AA)
        for pt in self.pixel_lms:
            cv2.circle(frame, pt, 4, (0, 80, 255), -1, cv2.LINE_AA)

    # ── Cleanup ────────────────────────────────────────────

    def reset_filters(self) -> None:
        for f in self._oef_x:
            f.reset()
        for f in self._oef_y:
            f.reset()
        self._prev_palm = None
        self._velocity = (0.0, 0.0)
        self._speed = 0.0

    def release(self) -> None:
        self.recognizer.close()
