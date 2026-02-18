"""
Mirror Board VR — Gesture Engine  (ML-First Hybrid)
=====================================================
Combines **MediaPipe Gesture Recognizer ML labels** with fine-grained
landmark distance checks for a robust, whole-hand gesture system.

How it works
────────────
  1. The ML model classifies the whole hand shape into one of:
       Closed_Fist · Open_Palm · Pointing_Up · Victory
       Thumb_Up · Thumb_Down · ILoveYou · None

  2. For gestures the ML model doesn't cover (pinch, marker-hold,
     thumb-middle-touch), we check raw landmark distances.

  3. We combine both signals:
       ML + Distance → final Action

  Priority order  (first match wins)
  ───────────────────────────────────
   Pinch distance < threshold        →  SELECT
   Thumb-Middle distance < threshold →  PLACE
   ML = Closed_Fist                  →  IDLE
   ML = Open_Palm                    →  ERASE
   Marker-hold band (T+I extended)   →  DRAW
   ML = Pointing_Up                  →  CURSOR
   ML = Victory (T+I+M)             →  LASER
   ML = ILoveYou                    →  LASER
   Fallback                          →  IDLE

Adaptive debounce: DRAW = 2 frames, others = 3 frames.
"""

from __future__ import annotations

import collections
from enum import Enum, auto

import config
from config import InteractionMode


class Action(Enum):
    IDLE   = auto()
    CURSOR = auto()
    DRAW   = auto()
    SELECT = auto()
    PLACE  = auto()
    ERASE  = auto()
    LASER  = auto()


class SwipeAction(Enum):
    """Directional swipe detected from hand velocity."""
    NONE  = auto()
    LEFT  = auto()
    RIGHT = auto()
    UP    = auto()
    DOWN  = auto()


# ML gesture name → quick-lookup set
_FIST_LABELS  = {"Closed_Fist"}
_PALM_LABELS  = {"Open_Palm"}
_POINT_LABELS = {"Pointing_Up"}
_PEACE_LABELS = {"Victory"}
_ILY_LABELS   = {"ILoveYou"}
_THUMB_LABELS = {"Thumb_Up", "Thumb_Down"}


class GestureEngine:
    """ML-first hybrid gesture classifier with adaptive debounce and hysteresis."""

    def __init__(self):
        self._pending:   Action = Action.IDLE
        self._confirmed: Action = Action.IDLE
        self._frames:    int    = 0
        self._hold_frames: int  = 0  # frames since last confirmed change

        # Swipe detection
        self._swipe_cooldown: int = 0

        # Confidence smoothing
        self._conf_buf: collections.deque = collections.deque(maxlen=10)

    # ── Public ──────────────────────────────────────────────

    def classify(
        self,
        ml_gesture:   str,
        ml_confidence: float,
        fingers:      list[int],
        pinch_dist:   float,
        place_dist:   float,
        mode: InteractionMode = InteractionMode.MANUAL,
    ) -> Action:
        """Return the debounced action for the current frame.

        Parameters
        ----------
        ml_gesture    : ML whole-hand classification string
        ml_confidence : ML confidence score [0..1]
        fingers       : [thumb, index, mid, ring, pinky] as 0/1  (rule fallback)
        pinch_dist    : px distance thumb-tip ↔ index-tip  (raw)
        place_dist    : px distance thumb-tip ↔ middle-tip (raw)
        mode          : current interaction mode
        """
        if mode == InteractionMode.GESTURE:
            raw = self._gesture_mode(
                ml_gesture, ml_confidence, fingers, pinch_dist, place_dist,
            )
        else:
            raw = self._manual_mode(
                ml_gesture, ml_confidence, fingers, pinch_dist, place_dist,
            )

        # Adaptive debounce with hysteresis
        if raw == self._pending:
            self._frames += 1
        else:
            self._pending = raw
            self._frames  = 1

        needed = (config.GESTURE_DEBOUNCE_DRAW
                  if raw == Action.DRAW
                  else config.GESTURE_DEBOUNCE_OTHER)

        # Hysteresis: switching AWAY from a confirmed action requires
        # extra frames, preventing flicker between two gestures
        if raw != self._confirmed and self._confirmed != Action.IDLE:
            needed += config.GESTURE_HYSTERESIS_FRAMES

        if self._frames >= needed:
            if self._confirmed != self._pending:
                self._hold_frames = 0
            self._confirmed = self._pending

        self._hold_frames += 1
        return self._confirmed

    def detect_swipe(
        self, velocity: tuple[float, float], speed: float,
    ) -> SwipeAction:
        """Detect directional swipe from hand velocity."""
        if self._swipe_cooldown > 0:
            self._swipe_cooldown -= 1
            return SwipeAction.NONE

        if speed < config.SWIPE_SPEED_THRESHOLD:
            return SwipeAction.NONE

        vx, vy = velocity
        if abs(vx) > abs(vy):
            result = SwipeAction.LEFT if vx < 0 else SwipeAction.RIGHT
        else:
            result = SwipeAction.UP if vy < 0 else SwipeAction.DOWN

        self._swipe_cooldown = 15
        return result

    def update_confidence(self, conf: float) -> None:
        """Feed ML confidence for temporal smoothing."""
        self._conf_buf.append(conf)

    @property
    def smoothed_confidence(self) -> float:
        """Temporally smoothed ML confidence."""
        if not self._conf_buf:
            return 0.0
        return sum(self._conf_buf) / len(self._conf_buf)

    def reset(self) -> None:
        self._pending     = Action.IDLE
        self._confirmed   = Action.IDLE
        self._frames      = 0
        self._hold_frames = 0
        self._swipe_cooldown = 0
        self._conf_buf.clear()

    # ── Manual mode ─────────────────────────────────────────
    #    User picks tools from toolbar; DRAW = use selected tool.
    #    ML gesture helps with IDLE / ERASE / CURSOR detection.

    @staticmethod
    def _manual_mode(
        mg: str, mc: float,
        fingers: list[int], pd: float, md: float,
    ) -> Action:
        thumb, index, mid, ring, pinky = fingers

        # ── Pen-hold posture: index up, ring & pinky down ──
        # When thumb touches index the "thumb-up" flag is unreliable
        # (tip moves inward), so we check two sub-cases:
        #   A) tips touching  (pd small)  — don't require thumb-up
        #   B) tips apart      (pd moderate) — require thumb-up
        pen_touch = (pd < config.PINCH_THRESHOLD
                     and index and not ring and not pinky)
        pen_ext   = (thumb and index and not ring and not pinky
                     and pd < config.DRAW_THUMB_INDEX_MAX)

        # 1) Pen-hold → DRAW  (highest priority — user is writing)
        if pen_touch or pen_ext:
            return Action.DRAW

        # 2) Pinch → SELECT  (only when NOT in pen-hold posture)
        if pd < config.PINCH_THRESHOLD:
            return Action.SELECT

        # 3) Thumb ↔ middle touch → PLACE
        if md < config.PLACE_THRESHOLD and thumb:
            return Action.PLACE

        # 4) ML: Fist → IDLE  (high confidence)
        if mg in _FIST_LABELS and mc > 0.6:
            return Action.IDLE

        # 5) ML: Pointing Up → CURSOR
        if mg in _POINT_LABELS and mc > 0.5:
            return Action.CURSOR

        # 6) Rule fallback: index only → CURSOR
        if index and not mid and not ring and not pinky:
            return Action.CURSOR

        # 7) ML: Victory / ILoveYou → CURSOR (in manual, no auto-laser)
        if mg in _PEACE_LABELS and mc > 0.5:
            return Action.CURSOR

        # 8) Rule fallback: peace sign → CURSOR
        if index and mid and not ring and not pinky and not thumb:
            return Action.CURSOR

        return Action.IDLE

    # ── Gesture mode ────────────────────────────────────────
    #    Hand poses auto-switch tools — ML gesture is primary signal.

    @staticmethod
    def _gesture_mode(
        mg: str, mc: float,
        fingers: list[int], pd: float, md: float,
    ) -> Action:
        thumb, index, mid, ring, pinky = fingers

        # ── Pen-hold posture: index up, ring & pinky down ──
        # Two sub-cases (same logic as manual mode):
        #   A) tips touching  — thumb-up unreliable, skip it
        #   B) tips apart     — require thumb-up
        pen_touch = (pd < config.PINCH_THRESHOLD
                     and index and not ring and not pinky)
        pen_ext   = (thumb and index and not ring and not pinky
                     and pd < config.DRAW_THUMB_INDEX_MAX)

        # 1) Pen-hold → DRAW  (highest priority)
        if pen_touch or pen_ext:
            # If middle also up + ML says Victory → LASER instead
            if mid and mg in _PEACE_LABELS and mc > 0.5:
                return Action.LASER
            return Action.DRAW

        # 2) Pinch → SELECT  (only when NOT in pen-hold posture)
        if pd < config.PINCH_THRESHOLD:
            return Action.SELECT

        # 3) Thumb ↔ middle touch → PLACE
        if md < config.PLACE_THRESHOLD and thumb:
            return Action.PLACE

        # 4) ML: Fist → IDLE
        if mg in _FIST_LABELS and mc > 0.55:
            return Action.IDLE

        # 5) ML: Open_Palm → ERASE
        if mg in _PALM_LABELS and mc > 0.55:
            return Action.ERASE

        # 6) Rule fallback: 4+ fingers → ERASE
        total = sum(fingers)
        if total >= 4 and index and mid and ring:
            return Action.ERASE

        # 7) ML: Victory → LASER
        if mg in _PEACE_LABELS and mc > 0.5:
            return Action.LASER

        # 8) ML: ILoveYou → LASER
        if mg in _ILY_LABELS and mc > 0.5:
            return Action.LASER

        # 9) ML: Pointing_Up → CURSOR
        if mg in _POINT_LABELS and mc > 0.5:
            return Action.CURSOR

        # 10) Rule fallback: index only → CURSOR
        if index and not mid and not ring and not pinky:
            return Action.CURSOR

        # 11) ML: Thumb up/down → IDLE
        if mg in _THUMB_LABELS:
            return Action.IDLE

        # 12) Fallback
        if total == 0:
            return Action.IDLE

        return Action.IDLE
