"""
Mirror Board VR — Hand Tracker  (Apple Vision Pro Edition)
==============================================================
Uses **MediaPipe Gesture Recognizer** — a whole-hand ML model that:

  1. Detects the hand in the frame
  2. Extracts 21 3D landmarks
  3. Feeds the full hand pose through a trained gesture-embedding network
  4. Outputs a holistic gesture classification:
       Closed_Fist · Open_Palm · Pointing_Up · Victory
       Thumb_Up · Thumb_Down · ILoveYou · None

Apple Vision Pro-inspired upgrades
──────────────────────────────────
  * Velocity-adaptive One Euro Filter (slow = ultra-smooth, fast = responsive)
  * 3D-aware pinch detection using z-axis depth data
  * Pinch state machine: OPEN → CONTACTING → PINCHED → RELEASING
  * Tap gesture detection: quick pinch-release within N frames
  * Hand stability scoring: measure jitter for confidence weighting
  * Continuous finger curl analysis (0..1 per finger)
  * Palm rejection: ignore gestures when palm faces away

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
       ├──→  Velocity-Adaptive One Euro Filter  ──→  smooth pixel coords
       │
       ├──→  Pinch State Machine  ──→  tap / hold / drag events
       │
       ├──→  Stability Scorer     ──→  jitter-weighted confidence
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
# Pinch State Machine  (Apple Vision Pro style)
# ============================================================

class PinchPhase:
    """Tracks the phase of thumb-index pinch like Apple Vision Pro."""
    OPEN       = "open"        # fingers apart
    CONTACTING = "contacting"  # fingers approaching (within hysteresis band)
    PINCHED    = "pinched"     # fingers touching / very close
    RELEASING  = "releasing"   # fingers moving apart (within hysteresis band)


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

    Apple Vision Pro-inspired features:
      * ml_gesture / ml_confidence — whole-hand ML classification
      * Velocity-adaptive One Euro Filter (smooth when slow, responsive when fast)
      * 3D-aware pinch detection with state machine (tap vs hold vs drag)
      * Hand stability scoring for jitter-weighted confidence
      * Continuous finger curl analysis (0..1 per finger)
      * Palm rejection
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

        # ── Pinch state machine (Apple-style) ──
        self._pinch_phase: str = PinchPhase.OPEN
        self._pinch_frames: int = 0          # frames in current pinch
        self._pinch_start_pos: tuple[int, int] | None = None  # position when pinch began
        self._pinch_movement: float = 0.0    # total px moved during pinch
        self._tap_detected: bool = False     # True for ONE frame after tap
        self._tap_cooldown: int = 0
        self._pinch_3d_dist: float = float("inf")  # 3D-aware distance

        # ── Hand stability ──
        self._stability_buf: list[tuple[int, int]] = []  # recent palm positions
        self._stability_score: float = 1.0  # 0=extremely jittery, 1=rock stable

        # ── Finger curls (continuous) ──
        self._finger_curls: list[float] = [0.0] * 5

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

                # Velocity-adaptive filter parameters
                spd = self._speed
                t_s = max(0.0, min(1.0, (spd - config.OEF_SPEED_SLOW)
                                       / (config.OEF_SPEED_FAST - config.OEF_SPEED_SLOW)))
                mc = config.OEF_MIN_CUTOFF_SLOW + t_s * (config.OEF_MIN_CUTOFF_FAST - config.OEF_MIN_CUTOFF_SLOW)
                bt = config.OEF_BETA_SLOW + t_s * (config.OEF_BETA_FAST - config.OEF_BETA_SLOW)
                self._oef_x[i]._min_cutoff = mc
                self._oef_x[i]._beta = bt
                self._oef_y[i]._min_cutoff = mc
                self._oef_y[i]._beta = bt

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

            # ── Hand stability scoring ──
            self._stability_buf.append(palm)
            if len(self._stability_buf) > config.STABILITY_WINDOW:
                self._stability_buf = self._stability_buf[-config.STABILITY_WINDOW:]
            if len(self._stability_buf) >= 3:
                positions = np.array(self._stability_buf, dtype=np.float64)
                mean_pos = positions.mean(axis=0)
                jitter = float(np.mean(np.linalg.norm(positions - mean_pos, axis=1)))
                # Map jitter to 0..1 stability score
                self._stability_score = max(0.0, min(1.0,
                    1.0 - (jitter - config.STABILITY_JITTER_LOW)
                        / (config.STABILITY_JITTER_HIGH - config.STABILITY_JITTER_LOW)
                ))

            # ── Finger curls ──
            self._finger_curls = self._compute_curls(raw_lms, raw)

            # ── 3D pinch distance ──
            self._pinch_3d_dist = self._compute_3d_pinch(raw_lms, w, h)

            # ── Pinch state machine ──
            self._update_pinch_state(filtered)

            return True

        self.landmarks     = None
        self.pixel_lms     = None
        self.raw_pixel_lms = None
        return False

    # ── Pinch state machine ────────────────────────────────

    def _update_pinch_state(self, filtered: list[tuple[int, int]]):
        """Apple Vision Pro-style pinch phases: OPEN → CONTACTING → PINCHED → RELEASING."""
        d = self._pinch_3d_dist
        idx_pos = filtered[8]  # index tip position

        # Tap cooldown
        self._tap_detected = False
        if self._tap_cooldown > 0:
            self._tap_cooldown -= 1

        prev_phase = self._pinch_phase

        if self._pinch_phase == PinchPhase.OPEN:
            if d < config.PINCH_ENTER_DISTANCE:
                self._pinch_phase = PinchPhase.CONTACTING
                self._pinch_frames = 0
                self._pinch_start_pos = idx_pos
                self._pinch_movement = 0.0

        elif self._pinch_phase == PinchPhase.CONTACTING:
            self._pinch_frames += 1
            if self._pinch_start_pos:
                dx = idx_pos[0] - self._pinch_start_pos[0]
                dy = idx_pos[1] - self._pinch_start_pos[1]
                self._pinch_movement = math.sqrt(dx * dx + dy * dy)
            if d < config.PINCH_ENTER_DISTANCE:
                if self._pinch_frames >= 2:  # confirm after 2 frames
                    self._pinch_phase = PinchPhase.PINCHED
            else:
                # Went back to open before confirming
                self._pinch_phase = PinchPhase.OPEN

        elif self._pinch_phase == PinchPhase.PINCHED:
            self._pinch_frames += 1
            if self._pinch_start_pos:
                dx = idx_pos[0] - self._pinch_start_pos[0]
                dy = idx_pos[1] - self._pinch_start_pos[1]
                self._pinch_movement = math.sqrt(dx * dx + dy * dy)
            if d > config.PINCH_EXIT_DISTANCE:
                self._pinch_phase = PinchPhase.RELEASING

        elif self._pinch_phase == PinchPhase.RELEASING:
            # Check if this was a tap (quick pinch + release)
            total_frames = self._pinch_frames
            if (total_frames <= config.TAP_MAX_FRAMES
                    and self._pinch_movement < config.TAP_MAX_MOVEMENT
                    and self._tap_cooldown == 0):
                self._tap_detected = True
                self._tap_cooldown = config.TAP_COOLDOWN_FRAMES
            self._pinch_phase = PinchPhase.OPEN
            self._pinch_frames = 0
            self._pinch_start_pos = None
            self._pinch_movement = 0.0

    def _compute_3d_pinch(self, raw_lms, w: int, h: int) -> float:
        """Compute 3D-aware pinch distance using z-axis depth data."""
        thumb = raw_lms[4]
        index = raw_lms[8]
        dx = (thumb.x - index.x) * w
        dy = (thumb.y - index.y) * h
        # z is in a different scale; weight it
        dz = (thumb.z - index.z) * w * config.PINCH_3D_WEIGHT
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _compute_curls(self, raw_lms, raw_px: list[tuple[int, int]]) -> list[float]:
        """Compute continuous finger curl values [0..1] per finger.
        Uses angle-based measurement for better accuracy than distance ratio.
        """
        wrist = np.array(raw_px[0], dtype=np.float64)

        # For each finger: measure angle at PIP joint (tip-PIP vs PIP-MCP)
        # Straighter finger → smaller angle → lower curl
        finger_joints = [
            # (tip, pip/ip, mcp/cmc)
            (4, 3, 2),     # thumb: tip, IP, CMC
            (8, 6, 5),     # index: tip, PIP, MCP
            (12, 10, 9),   # middle
            (16, 14, 13),  # ring
            (20, 18, 17),  # pinky
        ]

        curls: list[float] = []
        for tip_i, mid_i, base_i in finger_joints:
            tip  = np.array(raw_px[tip_i],  dtype=np.float64)
            mid  = np.array(raw_px[mid_i],  dtype=np.float64)
            base = np.array(raw_px[base_i], dtype=np.float64)

            # Vector from mid joint to tip and to base
            v1 = tip - mid
            v2 = base - mid
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)

            if len1 < 1e-6 or len2 < 1e-6:
                curls.append(0.5)
                continue

            # Angle at the mid joint (PIP)
            cos_angle = np.dot(v1, v2) / (len1 * len2)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = math.acos(float(cos_angle))  # radians

            # Straight finger ≈ π (180°), fully curled ≈ 0
            # Map: π → 0.0 (extended), 0 → 1.0 (curled)
            curl = 1.0 - (angle / math.pi)
            curl = max(0.0, min(1.0, curl))

            # Also factor in tip-to-wrist distance (backup signal)
            tip_wrist_d = float(np.linalg.norm(tip - wrist))
            base_wrist_d = float(np.linalg.norm(base - wrist))
            if base_wrist_d > 1e-6:
                dist_ratio = tip_wrist_d / base_wrist_d
                dist_curl = 1.0 - min(1.0, max(0.0, (dist_ratio - 0.3) / 1.2))
                # Blend angle-based and distance-based (angle is primary)
                curl = 0.7 * curl + 0.3 * dist_curl

            curls.append(round(curl, 3))

        return curls

    # ── Pinch state queries ────────────────────────────────

    @property
    def pinch_phase(self) -> str:
        """Current pinch phase: OPEN / CONTACTING / PINCHED / RELEASING."""
        return self._pinch_phase

    @property
    def is_pinched(self) -> bool:
        """True when fingers are in the PINCHED phase."""
        return self._pinch_phase == PinchPhase.PINCHED

    @property
    def is_tap(self) -> bool:
        """True for exactly ONE frame when a tap (quick pinch-release) is detected."""
        return self._tap_detected

    @property
    def is_pinch_holding(self) -> bool:
        """True when pinched for longer than TAP_MAX_FRAMES (it's a hold/drag, not a tap)."""
        return (self._pinch_phase == PinchPhase.PINCHED
                and self._pinch_frames > config.PINCH_HOLD_MIN_FRAMES)

    @property
    def is_pinch_dragging(self) -> bool:
        """True when holding a pinch AND hand has moved beyond dead zone."""
        return (self.is_pinch_holding
                and self._pinch_movement > config.PINCH_DRAG_DEAD_ZONE)

    @property
    def pinch_hold_frames(self) -> int:
        """Number of frames the current pinch has been held."""
        return self._pinch_frames

    # ── Stability ──────────────────────────────────────────

    @property
    def stability(self) -> float:
        """Hand stability score: 0.0 = very jittery, 1.0 = rock-solid."""
        return self._stability_score

    @property
    def is_stable(self) -> bool:
        """True when hand stability is above the gating threshold."""
        return self._stability_score > 0.3

    # ── Finger state (rule fallback) ───────────────────────

    def fingers_up(self) -> list[int]:
        """[thumb, index, middle, ring, pinky] as 0/1.
        Uses continuous curl values with configurable thresholds.
        """
        curls = self._finger_curls
        if not any(curls):
            # Fallback to old method if curls not computed
            return self._fingers_up_legacy()

        result: list[int] = []
        for c in curls:
            result.append(1 if c < config.CURL_EXTENDED_BELOW else 0)
        return result

    def _fingers_up_legacy(self) -> list[int]:
        """Legacy finger-up check using raw Y comparison."""
        lms = self.raw_pixel_lms
        if lms is None:
            return [0, 0, 0, 0, 0]

        out: list[int] = []
        tip = lms[self.TIP_IDS[0]]
        ip  = lms[self.PIP_IDS[0]]
        if self.handedness == "Right":
            out.append(1 if tip[0] < ip[0] else 0)
        else:
            out.append(1 if tip[0] > ip[0] else 0)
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
        """3D-aware pinch distance (uses z-axis)."""
        return self._pinch_3d_dist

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
        """Return [thumb, index, mid, ring, pinky] as 0.0 (straight) to 1.0 (curled)."""
        return list(self._finger_curls)

    def pinch_strength(self) -> float:
        """Continuous pinch value: 0.0 (open hand) to 1.0 (tips touching).
        Uses 3D-aware distance for more accurate detection.
        """
        d = self._pinch_3d_dist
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
        """Return 21×3 array of normalised landmarks (wrist-centred, scale-invariant)."""
        if self.landmarks is None:
            return None
        raw = np.array([(lm.x, lm.y, lm.z) for lm in self.landmarks],
                       dtype=np.float32)
        wrist = raw[0]
        centred = raw - wrist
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

        # Color skeleton by pinch phase for visual feedback
        if self._pinch_phase == PinchPhase.PINCHED:
            bone_color = (50, 255, 50)    # green when pinched
            joint_color = (50, 200, 255)  # yellow joints
        elif self._pinch_phase == PinchPhase.CONTACTING:
            bone_color = (50, 200, 200)   # yellow-ish approaching
            joint_color = (50, 150, 255)
        else:
            bone_color = (0, 255, 80)     # default green
            joint_color = (0, 80, 255)

        for a, b in conns:
            cv2.line(frame, self.pixel_lms[a], self.pixel_lms[b],
                     bone_color, 2, cv2.LINE_AA)
        for pt in self.pixel_lms:
            cv2.circle(frame, pt, 4, joint_color, -1, cv2.LINE_AA)

        # Draw pinch indicator between thumb and index
        if self.pixel_lms[4] and self.pixel_lms[8]:
            t, i = self.pixel_lms[4], self.pixel_lms[8]
            mid = ((t[0] + i[0]) // 2, (t[1] + i[1]) // 2)
            strength = self.pinch_strength()
            if strength > 0.3:
                r = int(8 * (1.0 - strength) + 3)
                alpha = min(1.0, strength * 1.5)
                color = (int(50 * (1 - strength) + 50 * strength),
                         int(255 * strength),
                         int(80 * (1 - strength)))
                cv2.circle(frame, mid, r, color, -1, cv2.LINE_AA)

    # ── Cleanup ────────────────────────────────────────────

    def reset_filters(self) -> None:
        for f in self._oef_x:
            f.reset()
        for f in self._oef_y:
            f.reset()
        self._prev_palm = None
        self._velocity = (0.0, 0.0)
        self._speed = 0.0
        self._pinch_phase = PinchPhase.OPEN
        self._pinch_frames = 0
        self._pinch_start_pos = None
        self._pinch_movement = 0.0
        self._tap_detected = False
        self._tap_cooldown = 0
        self._stability_buf.clear()
        self._stability_score = 1.0

    def release(self) -> None:
        self.recognizer.close()
