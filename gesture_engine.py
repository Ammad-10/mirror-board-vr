"""
Mirror Board VR — Gesture Engine  (Apple Vision Pro Edition)
=============================================================
Combines **MediaPipe Gesture Recognizer ML labels** with a
pinch state machine and finger curl analysis for Apple Vision Pro
quality gesture interaction.

Apple Vision Pro-inspired design
────────────────────────────────
  1. **Pinch = primary interaction** — like Apple, the thumb+index pinch
     is THE gesture. Quick pinch-release = TAP (select). Sustained
     pinch = HOLD (draw/drag). This replaces brittle distance thresholds.

  2. **Natural hand = idle** — a relaxed hand with slightly curled fingers
     is IDLE. No need for a closed fist.

  3. **Palm rejection** — when palm faces away from camera, force IDLE.

  4. **Stability gating** — ignore gesture changes during high hand jitter
     to prevent accidental triggers.

  5. **Confidence fusion** — combine ML confidence, curl analysis, temporal
     consistency, and hand stability for robust classification.

  6. **Smooth transitions** — exponential confidence smoothing with
     adaptive hysteresis prevents flickering.

Action mapping
──────────────
  Tap (quick pinch-release)           →  SELECT (toolbar clicks, portal)
  Pinch + hold + drag                 →  DRAW (pen, eraser, highlighter)
  Thumb + Middle touch                →  PLACE (move documents)
  Open Palm (ML)                      →  ERASE
  Point finger (ML or curl)           →  CURSOR
  Peace sign / ILoveYou (ML)          →  LASER
  Relaxed / Fist / Thumb gestures     →  IDLE

  Priority: DRAW > SELECT > PLACE > ERASE > LASER > CURSOR > IDLE
"""

from __future__ import annotations

import collections
import math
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
    """Apple Vision Pro-style gesture classifier.

    Uses the pinch state machine from HandTracker (tap / hold / drag)
    combined with ML gesture labels and finger curl analysis for
    robust, flicker-free gesture recognition.
    """

    def __init__(self):
        self._pending:   Action = Action.IDLE
        self._confirmed: Action = Action.IDLE
        self._frames:    int    = 0
        self._hold_frames: int  = 0  # frames since last confirmed change

        # Swipe detection
        self._swipe_cooldown: int = 0

        # Confidence smoothing
        self._conf_buf: collections.deque = collections.deque(maxlen=10)

        # Action probability smoothing (per-action EMA)
        self._action_scores: dict[Action, float] = {a: 0.0 for a in Action}

        # Tap event forwarding
        self._tap_event: bool = False

    # ── Public ──────────────────────────────────────────────

    def classify(
        self,
        ml_gesture:    str,
        ml_confidence: float,
        fingers:       list[int],
        pinch_dist:    float,
        place_dist:    float,
        mode:          InteractionMode = InteractionMode.MANUAL,
        # New Apple-style inputs
        is_pinched:      bool = False,
        is_tap:          bool = False,
        is_pinch_dragging: bool = False,
        is_pinch_holding:  bool = False,
        pinch_strength:  float = 0.0,
        finger_curls:    list[float] | None = None,
        palm_facing:     bool = True,
        stability:       float = 1.0,
    ) -> Action:
        """Return the debounced action for the current frame.

        Parameters
        ----------
        ml_gesture        : ML whole-hand classification string
        ml_confidence     : ML confidence score [0..1]
        fingers           : [thumb, index, mid, ring, pinky] as 0/1
        pinch_dist        : 3D-aware thumb-index distance (px)
        place_dist        : px distance thumb-tip ↔ middle-tip
        mode              : current interaction mode
        is_pinched        : True if pinch state machine says PINCHED
        is_tap            : True for one frame on quick pinch-release
        is_pinch_dragging : True when holding pinch + moving
        is_pinch_holding  : True when holding pinch past threshold
        pinch_strength    : continuous 0..1 pinch value
        finger_curls      : continuous [0..1] curl per finger
        palm_facing       : True if palm faces camera
        stability         : 0..1 hand stability score
        """
        if finger_curls is None:
            finger_curls = [0.0] * 5

        # Forward tap event
        self._tap_event = is_tap

        # ── Palm rejection (Apple VR-style strict filtering) ──
        if config.PALM_REJECT_ENABLED and not palm_facing:
            # Force IDLE when palm faces away - prevents accidental gestures
            raw = Action.IDLE
        elif mode == InteractionMode.GESTURE:
            raw = self._gesture_mode(
                ml_gesture, ml_confidence, fingers, pinch_dist, place_dist,
                is_pinched, is_tap, is_pinch_dragging, is_pinch_holding,
                pinch_strength, finger_curls, stability,
            )
        else:
            raw = self._manual_mode(
                ml_gesture, ml_confidence, fingers, pinch_dist, place_dist,
                is_pinched, is_tap, is_pinch_dragging, is_pinch_holding,
                pinch_strength, finger_curls, stability,
            )

        # ── Adaptive debounce with hysteresis ──
        if raw == self._pending:
            self._frames += 1
        else:
            self._pending = raw
            self._frames  = 1

        needed = (config.GESTURE_DEBOUNCE_DRAW
                  if raw == Action.DRAW
                  else config.GESTURE_DEBOUNCE_OTHER)

        # Hysteresis: switching AWAY from a confirmed action needs extra
        # frames — but TAP and SELECT bypass this for instant response
        if raw != self._confirmed and self._confirmed != Action.IDLE:
            if raw != Action.SELECT:
                needed += config.GESTURE_HYSTERESIS_FRAMES

        # Stability gating: if hand is very jittery, increase required frames
        # Apple VR-style: more aggressive filtering for jittery hands
        if stability < 0.25:
            needed += 3
        elif stability < 0.4:
            needed += 1

        if self._frames >= needed:
            if self._confirmed != self._pending:
                self._hold_frames = 0
            self._confirmed = self._pending

        # TAP always triggers SELECT instantly (1-frame override)
        if is_tap and self._confirmed != Action.DRAW:
            self._confirmed = Action.SELECT
            self._pending = Action.SELECT
            self._frames = needed

        self._hold_frames += 1
        return self._confirmed

    @property
    def is_tap_event(self) -> bool:
        """True for exactly one frame when a tap gesture fires."""
        return self._tap_event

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
        self._tap_event = False
        self._action_scores = {a: 0.0 for a in Action}

    # ── Manual mode ─────────────────────────────────────────
    #    User picks tools from toolbar; pinch-drag = use selected tool.
    #    Tap = select toolbar button.

    @staticmethod
    def _manual_mode(
        mg: str, mc: float,
        fingers: list[int], pd: float, md: float,
        is_pinched: bool, is_tap: bool, is_dragging: bool,
        is_holding: bool, pinch_str: float,
        curls: list[float], stability: float,
    ) -> Action:
        thumb, index, mid, ring, pinky = fingers

        # ── 1) Pinch-and-drag → DRAW (primary: Apple-style draw) ──
        #    When user pinches and moves, they're drawing/writing.
        if is_dragging and not ring and not pinky:
            return Action.DRAW

        # ── 2) Pinch hold (stationary) → DRAW ──
        #    Pinch held but not moving much yet — keep DRAW so strokes
        #    start immediately, not after movement threshold.
        if is_holding and not ring and not pinky:
            return Action.DRAW

        # ── 3) Pinch (just entered) → potential DRAW ──
        #    Short pinch that hasn't been classified as tap yet.
        #    Mark as DRAW to reduce latency for drawing.
        if is_pinched and index and not ring and not pinky:
            return Action.DRAW

        # ── 4) Tap → SELECT (instant, one-frame) ──
        if is_tap:
            return Action.SELECT

        # ── 5) Strong pinch without pen posture → SELECT ──
        if pd < config.PINCH_THRESHOLD and pinch_str > 0.85:
            # All fingers curled = SELECT, not DRAW
            if ring or pinky or (not index):
                return Action.SELECT

        # ── 6) Thumb ↔ middle touch → PLACE ──
        if md < config.PLACE_THRESHOLD and thumb:
            return Action.PLACE

        # ── 7) ML: Fist → IDLE ──
        if mg in _FIST_LABELS and mc > 0.55:
            return Action.IDLE

        # ── 8) ML: Pointing Up → CURSOR ──
        if mg in _POINT_LABELS and mc > 0.45:
            return Action.CURSOR

        # ── 9) Curl-based: index extended, rest curled → CURSOR ──
        if (len(curls) == 5
                and curls[1] < config.CURL_EXTENDED_BELOW  # index extended
                and curls[3] > config.CURL_CURLED_ABOVE    # ring curled
                and curls[4] > config.CURL_CURLED_ABOVE):  # pinky curled
            return Action.CURSOR

        # ── 10) ML: Victory/ILoveYou → CURSOR (manual mode) ──
        if mg in _PEACE_LABELS and mc > 0.5:
            return Action.CURSOR

        # ── 11) Peace sign rule → CURSOR ──
        if index and mid and not ring and not pinky and not thumb:
            return Action.CURSOR

        # ── 12) Natural idle: relaxed hand ──
        #    If most fingers are in the "neutral zone" (not fully extended,
        #    not fully curled), the hand is relaxed.  Apple treats this as idle.
        if len(curls) == 5:
            neutral_count = sum(1 for c in curls[1:]
                                if config.CURL_EXTENDED_BELOW <= c <= config.CURL_CURLED_ABOVE)
            if neutral_count >= 3:
                return Action.IDLE

        return Action.IDLE

    # ── Gesture mode ────────────────────────────────────────
    #    Hand poses auto-switch tools — ML gesture + pinch state.

    @staticmethod
    def _gesture_mode(
        mg: str, mc: float,
        fingers: list[int], pd: float, md: float,
        is_pinched: bool, is_tap: bool, is_dragging: bool,
        is_holding: bool, pinch_str: float,
        curls: list[float], stability: float,
    ) -> Action:
        thumb, index, mid, ring, pinky = fingers

        # ── 1) Pinch-and-drag → DRAW ──
        if is_dragging:
            # Only override to LASER if middle finger clearly extended
            # with strong ML confidence — prevents false LASER during draw
            if mid and not ring and not pinky and mg in _PEACE_LABELS and mc > 0.65:
                return Action.LASER
            return Action.DRAW

        # ── 2) Pinch hold → DRAW ──
        if is_holding:
            if mid and not ring and not pinky and mg in _PEACE_LABELS and mc > 0.65:
                return Action.LASER
            return Action.DRAW

        # ── 3) Pinch just entered → DRAW (low latency) ──
        if is_pinched:
            return Action.DRAW

        # ── 3b) Strong pinch strength → DRAW (catches early pinch) ──
        if pinch_str > 0.80 and index and not ring and not pinky:
            return Action.DRAW

        # ── 4) Tap → SELECT ──
        if is_tap:
            return Action.SELECT

        # ── 5) Strong pinch (all down) → SELECT ──
        if pd < config.PINCH_THRESHOLD and pinch_str > 0.85:
            if ring or pinky or (not index):
                return Action.SELECT

        # ── 6) Thumb ↔ middle touch → PLACE ──
        if md < config.PLACE_THRESHOLD and thumb:
            return Action.PLACE

        # ── 7) ML: Fist → IDLE ──
        if mg in _FIST_LABELS and mc > 0.55:
            return Action.IDLE

        # ── 8) ML: Open_Palm → ERASE (higher threshold + stability check to prevent accidental erase) ──
        if mg in _PALM_LABELS and mc > 0.65 and stability > 0.4:
            return Action.ERASE

        # ── 9) Curl-based erase: ALL 5 fingers clearly extended + stability check ──
        total = sum(fingers)
        if total == 5 and index and mid and ring and pinky and stability > 0.35:
            return Action.ERASE

        # ── 10) ML: Victory → LASER ──
        if mg in _PEACE_LABELS and mc > 0.45:
            return Action.LASER

        # ── 11) ML: ILoveYou → LASER ──
        if mg in _ILY_LABELS and mc > 0.45:
            return Action.LASER

        # ── 12) ML: Pointing_Up → CURSOR ──
        if mg in _POINT_LABELS and mc > 0.45:
            return Action.CURSOR

        # ── 13) Curl-based cursor: index extended only ──
        if (len(curls) == 5
                and curls[1] < config.CURL_EXTENDED_BELOW
                and curls[3] > config.CURL_CURLED_ABOVE
                and curls[4] > config.CURL_CURLED_ABOVE):
            return Action.CURSOR

        # ── 14) Thumb gestures → IDLE ──
        if mg in _THUMB_LABELS:
            return Action.IDLE

        # ── 15) Natural idle (relaxed hand) ──
        if len(curls) == 5:
            neutral_count = sum(1 for c in curls[1:]
                                if config.CURL_EXTENDED_BELOW <= c <= config.CURL_CURLED_ABOVE)
            if neutral_count >= 3:
                return Action.IDLE

        # ── 16) Fallback ──
        if total == 0:
            return Action.IDLE

        return Action.IDLE
