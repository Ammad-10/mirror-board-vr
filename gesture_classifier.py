"""
Mirror Board - Gesture Classifier (Production Build)
=====================================================
Dual-mode state machine:

  MANUAL MODE
    Thumb+Index ("marker hold")  ->  USE selected tool (pen / eraser / highlighter)
    Pinch (thumb+index close)    ->  SELECT toolbar icon
    Index only                   ->  MOVE cursor
    Everything else              ->  IDLE

  GESTURE MODE
    Thumb+Index                  ->  DRAW with pen
    Open palm (4-5 up)           ->  ERASE
    Pinch                        ->  SELECT
    Index only                   ->  MOVE
    Fist                         ->  IDLE

Split debounce: DRAW responds in 3 frames, others in 6.
"""

from __future__ import annotations

from enum import Enum, auto

import config
from config import InteractionMode


class Action(Enum):
    IDLE   = auto()
    DRAW   = auto()
    MOVE   = auto()
    ERASE  = auto()
    SELECT = auto()


class GestureClassifier:

    def __init__(self):
        self._pending: Action  = Action.IDLE
        self._confirmed: Action = Action.IDLE
        self._frames: int      = 0

    # ── Public ───────────────────────────────────────────────

    def classify(
        self,
        fingers: list[int],
        pinch_dist: float,
        mode: InteractionMode = InteractionMode.MANUAL,
    ) -> Action:
        if mode == InteractionMode.GESTURE:
            raw = self._gesture_mode(fingers, pinch_dist)
        else:
            raw = self._manual_mode(fingers, pinch_dist)

        # Adaptive debounce
        if raw == self._pending:
            self._frames += 1
        else:
            self._pending = raw
            self._frames = 1

        needed = (config.GESTURE_DEBOUNCE_DRAW
                  if raw == Action.DRAW
                  else config.GESTURE_DEBOUNCE_OTHER)
        if self._frames >= needed:
            self._confirmed = self._pending

        return self._confirmed

    def reset(self) -> None:
        self._pending   = Action.IDLE
        self._confirmed = Action.IDLE
        self._frames    = 0

    # ── Manual mode ──────────────────────────────────────────

    @staticmethod
    def _manual_mode(fingers: list[int], pd: float) -> Action:
        thumb, index, mid, ring, pinky = fingers

        if pd < config.PINCH_THRESHOLD:
            return Action.SELECT

        total = sum(fingers)
        if total == 0:
            return Action.IDLE

        # Thumb + index up, ring & pinky closed -> use active tool
        # Middle finger allowed (natural marker-hold posture)
        if (thumb and index and not ring and not pinky
                and config.DRAW_THUMB_INDEX_MIN < pd < config.DRAW_THUMB_INDEX_MAX):
            return Action.DRAW

        # Index only (pointing) -> move cursor
        if index and not mid and not ring and not pinky:
            return Action.MOVE

        # Peace sign (index + middle) -> also move
        if index and mid and not ring and not pinky and not thumb:
            return Action.MOVE

        return Action.IDLE

    # ── Gesture mode ─────────────────────────────────────────

    @staticmethod
    def _gesture_mode(fingers: list[int], pd: float) -> Action:
        thumb, index, mid, ring, pinky = fingers

        if pd < config.PINCH_THRESHOLD:
            return Action.SELECT

        total = sum(fingers)
        if total == 0:
            return Action.IDLE

        # DRAW first (priority over ERASE)
        # Thumb + index up, ring & pinky closed, marker-hold distance
        # Middle finger allowed — people naturally extend it
        if (thumb and index and not ring and not pinky
                and config.DRAW_THUMB_INDEX_MIN < pd < config.DRAW_THUMB_INDEX_MAX):
            return Action.DRAW

        # ERASE: open palm — all 5 fingers up
        if total >= 4 and index and mid and ring:
            return Action.ERASE

        # MOVE: index pointing (thumb down)
        if index and not mid and not ring and not pinky:
            return Action.MOVE

        # Peace sign -> MOVE
        if index and mid and not ring and not pinky and not thumb:
            return Action.MOVE

        return Action.IDLE
