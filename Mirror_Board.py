"""
Mirror Board VR - Main Application
=====================================
Premium gesture-controlled virtual whiteboard with VR-style interaction.

Features
--------
  * ML-based whole-hand gesture recognition (MediaPipe Gesture Recognizer)
  * Dual modes: Manual (toolbar) / Gesture (auto-switch)
  * Actions: DRAW, ERASE, SELECT, PLACE, LASER, CURSOR, IDLE
  * Catmull-Rom spline smoothing with stroke tapering
  * Velocity-based pressure simulation (variable-width strokes)
  * Tools: Pen, Eraser, Highlighter, Laser pointer
  * Document placement: load PDFs / images, move with PLACE gesture
  * Text annotations: place typed text on the canvas
  * 10-colour palette, 5 brush sizes
  * Unlimited undo/redo, clear, save-to-PNG
  * Mirror (camera overlay) / Whiteboard (with dot grid) display modes
  * Mouse interaction: draw, erase, toolbar, portal, document drag
  * Glass-morphism VR toolbar
  * Animated presence ring with pulse effect
  * Gesture confidence indicator bar
  * Smart hysteresis for flicker-free gesture transitions
  * Built-in help overlay (press ?)
  * Debug overlay for gesture tuning

Keyboard
--------
  Tab       Toggle Manual / Gesture mode
  M         Toggle Mirror / Whiteboard
  L / O     Load PDF / image document
  T         Add text annotation
  S         Save canvas as PNG
  C         Clear canvas
  H         Toggle hand skeleton overlay
  D         Toggle debug overlay
  ? / F1    Toggle help / documentation panel
  Delete    Remove top document
  +  / -    Scale top document
  PgUp / [  Previous PDF page
  PgDn / ]  Next PDF page
  Ctrl+Z    Undo
  Ctrl+Y    Redo
  Q / Esc   Quit

Mouse
-----
  Left drag       Draw with active tool (pen/eraser/highlighter)
  Left click      Select toolbar buttons, portal items
  Left drag doc   Move a document
  Right drag      Erase strokes
"""

from __future__ import annotations

import collections
import math
import os
import sys
import time

import cv2
import numpy as np

import config
from config import InteractionMode
from hand_tracker import HandTracker
from gesture_engine import GestureEngine, Action, SwipeAction
from canvas_engine import CanvasEngine
from document_manager import DocumentManager, open_file_dialog
from ui_overlay import Toolbar, rounded_rect
from vr_file_portal import VRFilePortal


# ============================================================
# Mouse state
# ============================================================

class MouseState:
    """Tracks mouse position and button state via OpenCV callback."""

    def __init__(self):
        self.pos: tuple[int, int] | None = None
        self.left_down = False
        self.right_down = False
        self._left_clicked = False   # edge-triggered: True for ONE frame
        self._right_clicked = False
        self._prev_left = False
        self._prev_right = False

    def callback(self, event, x, y, flags, param):
        self.pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.left_down = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.left_down = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.right_down = True
        elif event == cv2.EVENT_RBUTTONUP:
            self.right_down = False
        elif event == cv2.EVENT_MOUSEMOVE:
            # Update held state from flags (handles missed up events)
            self.left_down = bool(flags & cv2.EVENT_FLAG_LBUTTON)
            self.right_down = bool(flags & cv2.EVENT_FLAG_RBUTTON)

    def tick(self):
        """Call once per frame BEFORE reading clicked states."""
        self._left_clicked = self.left_down and not self._prev_left
        self._right_clicked = self.right_down and not self._prev_right
        self._prev_left = self.left_down
        self._prev_right = self.right_down

    @property
    def left_clicked(self) -> bool:
        """True only on the frame when left button was first pressed."""
        return self._left_clicked

    @property
    def right_clicked(self) -> bool:
        return self._right_clicked


# ============================================================
# Cursor trail
# ============================================================

class CursorTrail:
    """Fading trail behind the active cursor point."""

    def __init__(self, maxlen: int = config.TRAIL_LENGTH):
        self.pts: collections.deque = collections.deque(maxlen=maxlen)

    def add(self, pt: tuple[int, int]):
        self.pts.append(pt)

    def clear(self):
        self.pts.clear()

    def draw(self, frame: np.ndarray, color: tuple, base_r: int = 4):
        """Draw fading trail with Apple VR-style smooth fade."""
        n = len(self.pts)
        if n < 2:
            return
        for i, pt in enumerate(self.pts):
            # Smooth fade with exponential decay for natural feel
            a = (i + 1) / n
            fade = a * a  # quadratic fade for smoother tail
            r = max(1, int(base_r * fade))
            c = tuple(int(ch * fade * 0.6) for ch in color)  # brighter trail
            cv2.circle(frame, pt, r, c, -1, cv2.LINE_AA)


# ============================================================
# Laser trail
# ============================================================

class LaserTrail:
    """Glowing trail for the laser pointer."""

    def __init__(self, maxlen: int = config.LASER_TRAIL_LENGTH):
        self.pts: collections.deque = collections.deque(maxlen=maxlen)

    def add(self, pt: tuple[int, int]):
        self.pts.append(pt)

    def clear(self):
        self.pts.clear()

    def draw(self, frame: np.ndarray):
        n = len(self.pts)
        if n < 2:
            return
        for i in range(1, n):
            a = i / n
            thickness = max(1, int(3 * a))
            c = tuple(int(ch * a) for ch in config.LASER_COLOR)
            cv2.line(frame, self.pts[i - 1], self.pts[i],
                     c, thickness, cv2.LINE_AA)
        # Outer glow on last segment
        if n >= 2:
            cv2.line(frame, self.pts[-2], self.pts[-1],
                     config.LASER_GLOW_COLOR, 1, cv2.LINE_AA)


# ============================================================
# Animated presence ring
# ============================================================

def draw_presence_ring(frame, pos, action, t: float):
    """Draw a pulsing VR-style glow ring around the active hand point (Apple VR enhanced)."""
    if pos is None:
        return

    color_map = {
        Action.DRAW:   config.CURSOR_DRAW,
        Action.ERASE:  config.CURSOR_ERASE,
        Action.PLACE:  config.CURSOR_PLACE,
        Action.LASER:  config.CURSOR_LASER,
        Action.SELECT: config.CURSOR_SELECT,
    }
    color = color_map.get(action, config.CURSOR_IDLE)
    base_r = config.PRESENCE_RING_RADIUS
    pulse = config.PRESENCE_PULSE_AMOUNT

    # Sinusoidal pulse with smoother animation
    phase = math.sin(t * config.PRESENCE_PULSE_SPEED * 2.0 * math.pi)
    r = int(base_r * (1.0 + pulse * phase))
    a = config.PRESENCE_RING_ALPHA * (0.90 + 0.10 * phase)

    ov = frame.copy()
    # Main ring with enhanced visibility
    cv2.circle(ov, pos, r, color, 2, cv2.LINE_AA)
    # Secondary ring for depth
    cv2.circle(ov, pos, r + 6, color, 1, cv2.LINE_AA)
    # Extra outer glow for active actions (Apple VR-style)
    if action in (Action.DRAW, Action.LASER, Action.ERASE):
        glow_r = r + 12
        glow_color = tuple(int(c * 0.4) for c in color)
        cv2.circle(ov, pos, glow_r, glow_color, 1, cv2.LINE_AA)
        # Additional subtle outer ring
        cv2.circle(ov, pos, glow_r + 4, tuple(int(c * 0.2) for c in color), 1, cv2.LINE_AA)
    # Inner highlight dot for precision feedback
    if action == Action.DRAW:
        cv2.circle(ov, pos, 3, color, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)


# ============================================================
# Gesture confidence indicator
# ============================================================

def draw_gesture_bar(frame, ml_gesture: str, ml_confidence: float, w: int):
    """A small confidence bar in the top-right corner (Apple VR enhanced)."""
    if ml_gesture == "None":
        return

    bar_w = 140  # wider for better visibility
    bar_h = 8    # taller for clearer feedback
    x1 = w - bar_w - 16
    y1 = 16
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Label with improved contrast
    label = ml_gesture.replace("_", " ")
    cv2.putText(frame, label, (x1, y1 + bar_h + 18),
                font, 0.38, (180, 180, 195), 1, cv2.LINE_AA)

    # Bar background with rounded corners effect
    ov = frame.copy()
    rounded_rect(ov, (x1, y1), (x1 + bar_w, y1 + bar_h),
                 (35, 35, 45), -1, 4)
    cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)

    # Bar fill with gradient-like effect
    fill_w = int(bar_w * ml_confidence)
    bar_color = ((90, 255, 130) if ml_confidence > 0.7
                 else (90, 210, 255) if ml_confidence > 0.4
                 else (90, 90, 190))
    if fill_w > 0:
        rounded_rect(frame, (x1, y1), (x1 + fill_w, y1 + bar_h),
                     bar_color, -1, 4)
        # Highlight on top edge
        cv2.line(frame, (x1, y1), (x1 + fill_w, y1),
                 tuple(min(255, c + 30) for c in bar_color), 1, cv2.LINE_AA)

    # Confidence % with better visibility
    pct = f"{ml_confidence:.0%}"
    cv2.putText(frame, pct, (x1 + bar_w + 8, y1 + bar_h + 2),
                font, 0.32, (150, 150, 165), 1, cv2.LINE_AA)


# ============================================================
# Cursor drawing
# ============================================================

def draw_cursor(frame, pos, action, toolbar):
    """Draw context-aware cursor icon at *pos*."""
    if pos is None:
        return
    x, y = pos

    if action == Action.DRAW:
        tool = toolbar.active_tool
        if tool == "eraser":
            r = config.ERASER_RADIUS
            cv2.circle(frame, (x, y), r, config.CURSOR_ERASE, 1, cv2.LINE_AA)
            cv2.line(frame, (x - 5, y - 5), (x + 5, y + 5),
                     config.CURSOR_ERASE, 1, cv2.LINE_AA)
            cv2.line(frame, (x + 5, y - 5), (x - 5, y + 5),
                     config.CURSOR_ERASE, 1, cv2.LINE_AA)
        elif tool == "highlighter":
            r = max(4, toolbar.active_thickness)
            cv2.circle(frame, (x, y), r, config.CURSOR_DRAW, 1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), r // 2,
                       toolbar.active_color, -1, cv2.LINE_AA)
        else:
            # Pen cursor: filled dot + ring
            r = max(2, toolbar.active_thickness // 2)
            cv2.circle(frame, (x, y), r, toolbar.active_color, -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), r + 4,
                       config.CURSOR_DRAW, 2, cv2.LINE_AA)

    elif action == Action.ERASE:
        cv2.circle(frame, (x, y), config.ERASER_RADIUS,
                   config.CURSOR_ERASE, 2, cv2.LINE_AA)
        # Crosshair inside eraser circle
        s = config.ERASER_RADIUS // 3
        cv2.line(frame, (x - s, y), (x + s, y),
                 config.CURSOR_ERASE, 1, cv2.LINE_AA)
        cv2.line(frame, (x, y - s), (x, y + s),
                 config.CURSOR_ERASE, 1, cv2.LINE_AA)

    elif action == Action.PLACE:
        s = 12
        cv2.line(frame, (x - s, y), (x + s, y),
                 config.CURSOR_PLACE, 2, cv2.LINE_AA)
        cv2.line(frame, (x, y - s), (x, y + s),
                 config.CURSOR_PLACE, 2, cv2.LINE_AA)
        for dx, dy in [(-s, 0), (s, 0), (0, -s), (0, s)]:
            ex, ey = x + dx, y + dy
            cv2.circle(frame, (ex, ey), 3, config.CURSOR_PLACE,
                       -1, cv2.LINE_AA)

    elif action == Action.LASER:
        cv2.circle(frame, (x, y), config.LASER_GLOW_RADIUS,
                   config.LASER_GLOW_COLOR, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), config.LASER_DOT_RADIUS,
                   config.LASER_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), config.LASER_DOT_RADIUS + 2,
                   (255, 255, 255), 1, cv2.LINE_AA)

    elif action == Action.SELECT:
        cv2.circle(frame, (x, y), 14, config.CURSOR_SELECT, 2, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 5, config.CURSOR_SELECT, -1, cv2.LINE_AA)

    elif action == Action.CURSOR:
        s = 10
        cv2.line(frame, (x - s, y), (x + s, y),
                 config.CURSOR_IDLE, 1, cv2.LINE_AA)
        cv2.line(frame, (x, y - s), (x, y + s),
                 config.CURSOR_IDLE, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 3, config.CURSOR_IDLE, -1, cv2.LINE_AA)

    else:
        cv2.circle(frame, (x, y), 3, config.CURSOR_IDLE, -1, cv2.LINE_AA)


# ============================================================
# Status bar
# ============================================================

def draw_status_bar(frame, toolbar, action, w, h, fps: float, doc_mgr,
                    stroke_count: int):
    """Frosted status bar at the bottom of the frame."""
    bh = config.STATUS_HEIGHT
    y1 = h - bh
    ov = frame.copy()
    cv2.rectangle(ov, (0, y1), (w, h), config.STATUS_BG, -1)
    cv2.addWeighted(ov, config.STATUS_ALPHA, frame,
                    1 - config.STATUS_ALPHA, 0, frame)
    cv2.line(frame, (0, y1), (w, y1), (40, 40, 50), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    yt = h - 10
    xc = 14

    # Mode badge
    is_m = toolbar.interaction_mode == InteractionMode.MANUAL
    ml = "MANUAL" if is_m else "GESTURE"
    mc = config.MODE_MANUAL_COLOR if is_m else config.MODE_GESTURE_COLOR
    (tw, _), _ = cv2.getTextSize(ml, font, 0.38, 1)
    rounded_rect(frame, (xc - 3, y1 + 5), (xc + tw + 5, h - 5),
                  tuple(c // 5 for c in mc), -1, 3)
    cv2.putText(frame, ml, (xc, yt), font, 0.38, mc, 1, cv2.LINE_AA)
    xc += tw + 18

    # Tool
    tl = toolbar.active_tool.upper()
    tc = (config.TOOLBAR_ICON_ACTIVE
          if action == Action.DRAW else config.TOOLBAR_TEXT_DIM)
    cv2.putText(frame, tl, (xc, yt), font, 0.40, tc, 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(tl, font, 0.40, 1)
    xc += tw + 14

    # Color swatch
    cv2.circle(frame, (xc + 5, y1 + bh // 2), 6,
               toolbar.active_color, -1, cv2.LINE_AA)
    cv2.circle(frame, (xc + 5, y1 + bh // 2), 7, (75, 75, 85), 1, cv2.LINE_AA)
    xc += 22

    # Size
    cv2.putText(frame, f"{toolbar.active_thickness}px", (xc, yt),
                font, 0.34, config.TOOLBAR_TEXT_DIM, 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(f"{toolbar.active_thickness}px", font, 0.34, 1)
    xc += tw + 14

    # Stroke count
    if stroke_count > 0:
        st = f"{stroke_count} stroke{'s' if stroke_count != 1 else ''}"
        cv2.putText(frame, st, (xc, yt), font, 0.34,
                    config.TOOLBAR_TEXT_DIM, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(st, font, 0.34, 1)
        xc += tw + 14

    # Documents count
    ndocs = len(doc_mgr.cards)
    if ndocs > 0:
        dt = f"{ndocs} doc{'s' if ndocs > 1 else ''}"
        cv2.putText(frame, dt, (xc, yt), font, 0.34,
                    config.CURSOR_PLACE, 1, cv2.LINE_AA)

    # -- Right side --
    dt = "MIRROR" if toolbar.mirror_mode else "BOARD"
    (tw_d, _), _ = cv2.getTextSize(dt, font, 0.32, 1)
    cv2.putText(frame, dt, (w - tw_d - 14, yt),
                font, 0.32, config.TOOLBAR_TEXT_DIM, 1, cv2.LINE_AA)

    tw_f = 0
    if config.SHOW_FPS:
        fps_t = f"{fps:.0f} FPS"
        (tw_f, _), _ = cv2.getTextSize(fps_t, font, 0.32, 1)
        fc = ((80, 180, 80) if fps > 20
              else (80, 180, 220) if fps > 10
              else (80, 80, 220))
        cv2.putText(frame, fps_t, (w - tw_d - tw_f - 30, yt),
                    font, 0.32, fc, 1, cv2.LINE_AA)

    # Action state
    labels = {
        Action.IDLE: "IDLE", Action.DRAW: "DRAWING",
        Action.CURSOR: "HOVER", Action.ERASE: "ERASING",
        Action.SELECT: "SELECT", Action.PLACE: "PLACING",
        Action.LASER: "LASER",
    }
    gt = labels.get(action, "")
    gc = {
        Action.DRAW: config.CURSOR_DRAW,
        Action.ERASE: config.CURSOR_ERASE,
        Action.PLACE: config.CURSOR_PLACE,
        Action.LASER: config.CURSOR_LASER,
    }.get(action, config.TOOLBAR_TEXT_DIM)
    (tw_g, _), _ = cv2.getTextSize(gt, font, 0.34, 1)
    gx = w - tw_d - (tw_f + 30 if config.SHOW_FPS else 0) - tw_g - 24
    cv2.putText(frame, gt, (gx, yt), font, 0.34, gc, 1, cv2.LINE_AA)
    cv2.circle(frame, (gx + tw_g + 8, y1 + bh // 2), 2,
               config.TOOLBAR_SEPARATOR, -1, cv2.LINE_AA)


# ============================================================
# Notifications
# ============================================================

_notif_end = 0.0
_notif_text = ""
_notif_start = 0.0


def flash(text: str, dur: float = 1.3):
    global _notif_end, _notif_text, _notif_start
    _notif_start = time.time()
    _notif_end = time.time() + dur
    _notif_text = text


def draw_notification(frame, w, h):
    now = time.time()
    rem = _notif_end - now
    elapsed = now - _notif_start
    if rem <= 0:
        return

    # Fade-in / fade-out
    fade_in = min(1.0, elapsed / 0.15)
    fade_out = min(1.0, rem / 0.3)
    alpha = fade_in * fade_out

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(_notif_text, font, 0.9, 2)
    cx, cy = w // 2, h // 2
    ov = frame.copy()
    rounded_rect(ov, (cx - tw // 2 - 22, cy - th // 2 - 14),
                  (cx + tw // 2 + 22, cy + th // 2 + 14),
                  (18, 18, 24), -1, 12)
    cv2.addWeighted(ov, 0.80 * alpha, frame, 1 - 0.80 * alpha, 0, frame)
    tc = tuple(int(215 * alpha) for _ in range(3))
    cv2.putText(frame, _notif_text, (cx - tw // 2, cy + th // 2),
                font, 0.9, tc, 2, cv2.LINE_AA)


# ============================================================
# Help / Documentation overlay
# ============================================================

def draw_help_overlay(frame, w, h):
    """Full-screen help panel showing all gestures and keyboard shortcuts."""
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, h), (12, 12, 18), -1)
    cv2.addWeighted(ov, config.HELP_BG_ALPHA, frame,
                    1 - config.HELP_BG_ALPHA, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    tc = config.HELP_TITLE_COLOR
    sc = config.HELP_SECTION_COLOR
    kc = config.HELP_KEY_COLOR
    txc = config.HELP_TEXT_COLOR
    dc = config.HELP_DIM_COLOR

    cx = w // 2
    y = 50

    # Title
    title = "MIRROR BOARD VR  -  GUIDE"
    (tw, _), _ = cv2.getTextSize(title, font, 0.85, 2)
    cv2.putText(frame, title, (cx - tw // 2, y), font, 0.85, tc, 2, cv2.LINE_AA)
    y += 14
    cv2.line(frame, (cx - tw // 2, y), (cx + tw // 2, y), tc, 1, cv2.LINE_AA)
    y += 35

    # Two-column layout
    col1_x = w // 2 - 320
    col2_x = w // 2 + 40

    # -- Column 1: Gestures --
    cv2.putText(frame, "GESTURES", (col1_x, y), font, 0.55, sc, 1, cv2.LINE_AA)
    y1 = y + 28
    lh = 26  # line height

    gestures = [
        ("Thumb + Index touch", "DRAW / WRITE", config.CURSOR_DRAW),
        ("Open Palm", "ERASE", config.CURSOR_ERASE),
        ("Point finger", "CURSOR / HOVER", config.CURSOR_IDLE),
        ("Peace sign (V)", "LASER POINTER", config.CURSOR_LASER),
        ("Pinch (all down)", "SELECT / TOOLBAR", config.CURSOR_SELECT),
        ("Thumb + Middle", "PLACE DOCUMENT", config.CURSOR_PLACE),
        ("Closed Fist", "IDLE / PAUSE", dc),
        ("Thumb Up / Down", "IDLE", dc),
        ("Swipe Left / Right", "UNDO / REDO", (180, 180, 200)),
    ]

    for gesture_name, action_name, color in gestures:
        cv2.putText(frame, gesture_name, (col1_x + 8, y1),
                    font, 0.40, txc, 1, cv2.LINE_AA)
        cv2.putText(frame, "->", (col1_x + 200, y1),
                    font, 0.35, dc, 1, cv2.LINE_AA)
        cv2.putText(frame, action_name, (col1_x + 225, y1),
                    font, 0.40, color, 1, cv2.LINE_AA)
        y1 += lh

    y1 += 12
    cv2.putText(frame, "MODES", (col1_x, y1), font, 0.55, sc, 1, cv2.LINE_AA)
    y1 += 28

    modes = [
        ("Manual", "Pick tools from toolbar, draw with pen-hold"),
        ("Gesture", "Hand poses auto-switch tools"),
    ]
    for mode_name, desc in modes:
        cv2.putText(frame, mode_name, (col1_x + 8, y1),
                    font, 0.40, kc, 1, cv2.LINE_AA)
        cv2.putText(frame, desc, (col1_x + 80, y1),
                    font, 0.35, dc, 1, cv2.LINE_AA)
        y1 += lh

    y1 += 12
    cv2.putText(frame, "TOOLS", (col1_x, y1), font, 0.55, sc, 1, cv2.LINE_AA)
    y1 += 28

    tools = [
        ("Pen", "Draw with pressure-sensitive strokes"),
        ("Eraser", "Erase strokes with circular eraser"),
        ("Highlighter", "Semi-transparent overlay strokes"),
        ("Laser", "Temporary pointer (no mark left)"),
    ]
    for tool_name, desc in tools:
        cv2.putText(frame, tool_name, (col1_x + 8, y1),
                    font, 0.40, tc, 1, cv2.LINE_AA)
        cv2.putText(frame, desc, (col1_x + 100, y1),
                    font, 0.35, dc, 1, cv2.LINE_AA)
        y1 += lh

    # -- Column 2: Keyboard shortcuts --
    y2 = y + 28
    cv2.putText(frame, "KEYBOARD SHORTCUTS", (col2_x, y - 1),
                font, 0.55, sc, 1, cv2.LINE_AA)

    shortcuts = [
        ("Tab", "Toggle Manual / Gesture mode"),
        ("M", "Toggle Mirror / Whiteboard"),
        ("L / O", "Open VR File Portal"),
        ("T", "Add text annotation"),
        ("S", "Save canvas to PNG"),
        ("C", "Clear all strokes"),
        ("H", "Toggle hand skeleton"),
        ("D", "Toggle debug overlay"),
        ("? / F1", "Toggle this help panel"),
        ("Delete", "Remove top document"),
        ("+ / -", "Scale top document"),
        ("[ / ]", "Navigate PDF pages"),
        ("Ctrl+Z", "Undo last stroke"),
        ("Ctrl+Y", "Redo last stroke"),
        ("Q / Esc", "Quit application"),
    ]

    for key, desc in shortcuts:
        (kw, _), _ = cv2.getTextSize(key, font, 0.38, 1)
        rounded_rect(frame, (col2_x + 4, y2 - 14), (col2_x + kw + 16, y2 + 4),
                      (35, 35, 45), -1, 4)
        cv2.putText(frame, key, (col2_x + 10, y2),
                    font, 0.38, kc, 1, cv2.LINE_AA)
        cv2.putText(frame, desc, (col2_x + kw + 28, y2),
                    font, 0.38, txc, 1, cv2.LINE_AA)
        y2 += lh

    # Mouse section
    y2 += 12
    cv2.putText(frame, "MOUSE", (col2_x, y2), font, 0.55, sc, 1, cv2.LINE_AA)
    y2 += 28

    mouse_info = [
        ("Left drag", "Draw with active tool"),
        ("Left click", "Select toolbar / portal buttons"),
        ("Left drag doc", "Move document"),
        ("Right drag", "Erase strokes"),
    ]
    for key, desc in mouse_info:
        (kw, _), _ = cv2.getTextSize(key, font, 0.38, 1)
        rounded_rect(frame, (col2_x + 4, y2 - 14), (col2_x + kw + 16, y2 + 4),
                      (35, 35, 45), -1, 4)
        cv2.putText(frame, key, (col2_x + 10, y2),
                    font, 0.38, kc, 1, cv2.LINE_AA)
        cv2.putText(frame, desc, (col2_x + kw + 28, y2),
                    font, 0.38, txc, 1, cv2.LINE_AA)
        y2 += lh

    # Footer
    footer = "Press ? or F1 to close"
    (fw, _), _ = cv2.getTextSize(footer, font, 0.38, 1)
    cv2.putText(frame, footer, (cx - fw // 2, h - 30),
                font, 0.38, dc, 1, cv2.LINE_AA)


# ============================================================
# Debug overlay
# ============================================================

def _draw_debug(frame, tracker, gesture, action):
    """Developer debug panel showing ML gesture, finger states, distances."""
    fingers = tracker.fingers_up()
    pd = tracker.thumb_index_dist()
    md = tracker.thumb_middle_dist()
    labels = ["T", "I", "M", "R", "P"]
    font = cv2.FONT_HERSHEY_SIMPLEX

    y0 = 90
    x0 = 10
    ov = frame.copy()
    cv2.rectangle(ov, (x0, y0 - 18), (x0 + 290, y0 + 215), (10, 10, 14), -1)
    cv2.addWeighted(ov, 0.82, frame, 0.18, 0, frame)

    # ML gesture label + confidence (raw / smoothed)
    mg = tracker.ml_gesture
    mc = tracker.ml_confidence
    sc = gesture.smoothed_confidence
    mg_color = (120, 220, 255) if mc > 0.6 else (100, 100, 130)
    cv2.putText(frame, f"ML: {mg} ({mc:.0%}/{sc:.0%})", (x0, y0),
                font, 0.42, mg_color, 1, cv2.LINE_AA)

    # Finger states
    for i, (lbl, val) in enumerate(zip(labels, fingers)):
        c = (80, 255, 120) if val else (80, 80, 100)
        cv2.putText(frame, f"{lbl}:{val}", (x0 + i * 40, y0 + 22),
                    font, 0.42, c, 1, cv2.LINE_AA)

    cv2.putText(frame, f"T-I dist: {pd:.0f}px", (x0, y0 + 44),
                font, 0.38, (180, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"T-M dist: {md:.0f}px", (x0, y0 + 64),
                font, 0.38, (180, 180, 200), 1, cv2.LINE_AA)

    raw_label = gesture._pending.name
    conf_label = action.name
    cv2.putText(frame, f"Raw: {raw_label}", (x0, y0 + 84),
                font, 0.38, (180, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Confirmed: {conf_label}", (x0, y0 + 104),
                font, 0.38, (255, 200, 80), 1, cv2.LINE_AA)

    # Hysteresis info
    hf = gesture._hold_frames
    df = gesture._frames
    cv2.putText(frame, f"Hold: {hf}  Debounce: {df}", (x0, y0 + 124),
                font, 0.34, (130, 130, 150), 1, cv2.LINE_AA)

    # Hand speed & pinch strength
    spd = tracker.hand_speed()
    ps = tracker.pinch_strength()
    cv2.putText(frame, f"Speed: {spd:.0f}  Pinch: {ps:.0%}", (x0, y0 + 144),
                font, 0.34, (130, 130, 150), 1, cv2.LINE_AA)

    # Pinch state machine (Apple-style)
    phase = tracker.pinch_phase
    phase_colors = {
        "open": (130, 130, 150), "contacting": (80, 200, 200),
        "pinched": (80, 255, 80), "releasing": (100, 150, 255),
    }
    pc = phase_colors.get(phase, (130, 130, 150))
    tap_str = " TAP!" if tracker.is_tap else ""
    drag_str = " DRAG" if tracker.is_pinch_dragging else (
        " HOLD" if tracker.is_pinch_holding else "")
    cv2.putText(frame, f"Pinch: {phase.upper()}{tap_str}{drag_str}", (x0, y0 + 162),
                font, 0.34, pc, 1, cv2.LINE_AA)

    # Stability score
    stab = tracker.stability
    stab_color = (80, 255, 80) if stab > 0.7 else (
        (80, 200, 200) if stab > 0.3 else (100, 100, 255))
    cv2.putText(frame, f"Stability: {stab:.0%}", (x0 + 150, y0 + 162),
                font, 0.34, stab_color, 1, cv2.LINE_AA)

    # Finger curl values
    curls = tracker.finger_curl_values()
    curl_str = "  ".join(f"{labels[i]}:{curls[i]:.1f}" for i in range(5))
    cv2.putText(frame, f"Curl: {curl_str}", (x0, y0 + 180),
                font, 0.30, (130, 130, 150), 1, cv2.LINE_AA)

    # Palm direction & depth
    facing = "CAM" if tracker.palm_facing_camera() else "AWAY"
    depth = tracker.z_depth()
    cv2.putText(frame, f"Palm: {facing}  Z: {depth:.2f}", (x0, y0 + 198),
                font, 0.30, (130, 130, 150), 1, cv2.LINE_AA)


# ============================================================
# Text annotation dialog
# ============================================================

def open_text_dialog() -> str | None:
    """Open a dialog to enter text annotation."""
    try:
        import tkinter as tk
        from tkinter import simpledialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        text = simpledialog.askstring(
            "Add Text Annotation",
            "Enter text to place on the board:",
            parent=root,
        )
        root.destroy()
        return text if text and text.strip() else None
    except Exception:
        return None


# ============================================================
# Text Annotation Manager
# ============================================================

class TextAnnotation:
    """A text label placed on the canvas."""

    def __init__(self, text: str, x: int, y: int,
                 color: tuple = config.TEXT_DEFAULT_COLOR,
                 scale: float = config.TEXT_DEFAULT_FONT_SCALE):
        self.text = text
        self.x = x
        self.y = y
        self.color = color
        self.scale = scale

    def render(self, frame: np.ndarray):
        font = cv2.FONT_HERSHEY_SIMPLEX
        thick = config.TEXT_DEFAULT_THICKNESS
        (tw, th), baseline = cv2.getTextSize(self.text, font, self.scale, thick)

        pad = config.TEXT_BG_PADDING
        bx1 = self.x - pad
        by1 = self.y - th - pad
        bx2 = self.x + tw + pad
        by2 = self.y + baseline + pad

        # Semi-transparent background
        ov = frame.copy()
        rounded_rect(ov, (bx1, by1), (bx2, by2),
                      config.TEXT_BG_COLOR, -1, 6)
        a = config.TEXT_BG_ALPHA
        cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)

        # Text with slight shadow for readability
        cv2.putText(frame, self.text, (self.x + 1, self.y + 1),
                    font, self.scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.putText(frame, self.text, (self.x, self.y),
                    font, self.scale, self.color, thick, cv2.LINE_AA)


class TextManager:
    """Manages text annotations on the canvas."""

    def __init__(self):
        self.annotations: list[TextAnnotation] = []

    def add(self, text: str, x: int, y: int, color: tuple):
        self.annotations.append(TextAnnotation(text, x, y, color))

    def remove_last(self) -> bool:
        if self.annotations:
            self.annotations.pop()
            return True
        return False

    def clear(self):
        self.annotations.clear()

    def render(self, frame: np.ndarray):
        for ann in self.annotations:
            ann.render(frame)


# ============================================================
# Whiteboard grid
# ============================================================

def draw_grid(frame):
    """Draw a subtle dot grid for Whiteboard mode."""
    if not config.GRID_ENABLED:
        return
    h, w = frame.shape[:2]
    sp = config.GRID_SPACING
    r = config.GRID_DOT_RADIUS
    c = config.GRID_COLOR
    for y in range(sp, h - config.STATUS_HEIGHT, sp):
        for x in range(sp, w, sp):
            cv2.circle(frame, (x, y), r, c, -1, cv2.LINE_AA)


# ============================================================
# FPS counter
# ============================================================

class FPSCounter:
    """Sliding-window FPS calculator."""

    def __init__(self, window: int = 30):
        self._times: collections.deque = collections.deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ============================================================
# Startup banner
# ============================================================

_startup_end = 0.0


def show_startup_banner():
    global _startup_end
    _startup_end = time.time() + 3.0


def draw_startup_banner(frame, w, h):
    """Enhanced startup banner with Apple VR-style welcome message."""
    rem = _startup_end - time.time()
    if rem <= 0:
        return

    alpha = min(1.0, rem / 0.5) * 0.75  # slightly more opaque
    font = cv2.FONT_HERSHEY_SIMPLEX

    lines = [
        ("Mirror Board VR", 0.95, 2, config.HELP_TITLE_COLOR),
        ("Premium Gesture-Controlled Whiteboard", 0.45, 1, (180, 180, 200)),
        ("Press ? for help  |  Tab to switch modes", 0.40, 1, (150, 150, 170)),
    ]

    cy = h // 2 - 30
    ov = frame.copy()
    rounded_rect(ov, (w // 2 - 280, cy - 50), (w // 2 + 280, cy + 60),
                  (16, 16, 22), -1, 18)
    # Subtle border glow
    rounded_rect(ov, (w // 2 - 280, cy - 50), (w // 2 + 280, cy + 60),
                  config.TOOLBAR_ACCENT, 1, 18)
    cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0, frame)

    for i, (text, scale, thick, color) in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        fade = min(1.0, rem / 0.5)
        tc = tuple(int(c * fade) for c in color)
        cv2.putText(frame, text, (w // 2 - tw // 2, cy),
                    font, scale, tc, thick, cv2.LINE_AA)
        cy += th + (20 if i == 0 else 14)


# ============================================================
# Main
# ============================================================

def main():
    # -- Camera --
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.FPS)

    if not cap.isOpened():
        print("[Mirror Board VR] ERROR: Cannot open camera.")
        sys.exit(1)

    print("[Mirror Board VR] Warming up camera ...")
    test_frame = None
    for _ in range(40):
        ok, test_frame = cap.read()
        if ok and test_frame is not None and test_frame.size > 0:
            break
        time.sleep(0.1)
    if test_frame is None or test_frame.size == 0:
        print("[Mirror Board VR] ERROR: Camera not responding.")
        sys.exit(1)

    h, w = test_frame.shape[:2]
    print(f"[Mirror Board VR] Camera: {w}x{h}")

    # -- Modules --
    tracker   = HandTracker()
    gesture   = GestureEngine()
    canvas    = CanvasEngine(w, h)
    doc_mgr   = DocumentManager()
    toolbar   = Toolbar(w)
    trail     = CursorTrail()
    laser_tr  = LaserTrail()
    fps       = FPSCounter()
    text_mgr  = TextManager()
    portal    = VRFilePortal(w, h)

    mouse = MouseState()

    drawing    = False
    mouse_drawing = False      # True while drawing with mouse drag
    mouse_placing = False      # True while dragging a document with mouse
    placing    = False
    show_hand  = config.SHOW_HAND
    show_debug = False
    show_help  = False

    save_dir = os.path.join(os.path.dirname(__file__), "saves")
    os.makedirs(save_dir, exist_ok=True)

    show_startup_banner()
    app_start = time.perf_counter()
    
    # First-time user hint (show after startup banner)
    first_run_hint_shown = False
    first_run_hint_time = 0.0

    # -- Create window and register mouse callback --
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(config.WINDOW_NAME, mouse.callback)

    print(f"[Mirror Board VR] Mode: {toolbar.interaction_mode.name}")
    print("[Mirror Board VR] Tab=mode  M=display  L=load  T=text  "
          "D=debug  ?=help  S=save  C=clear  H=skeleton  Q=quit")

    # -- Main loop --
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        cur_fps = fps.tick()
        t_now = time.perf_counter() - app_start  # for animations

        # -- Mouse state update --
        mouse.tick()

        # -- Hand tracking --
        found = tracker.process(frame)

        if found:
            fingers    = tracker.fingers_up()
            pinch_dist = tracker.thumb_index_dist()
            place_dist = tracker.thumb_middle_dist()
            action     = gesture.classify(
                ml_gesture=tracker.ml_gesture,
                ml_confidence=tracker.ml_confidence,
                fingers=fingers,
                pinch_dist=pinch_dist,
                place_dist=place_dist,
                mode=toolbar.interaction_mode,
                # Apple Vision Pro-style inputs
                is_pinched=tracker.is_pinched,
                is_tap=tracker.is_tap,
                is_pinch_dragging=tracker.is_pinch_dragging,
                is_pinch_holding=tracker.is_pinch_holding,
                pinch_strength=tracker.pinch_strength(),
                finger_curls=tracker.finger_curl_values(),
                palm_facing=tracker.palm_facing_camera(),
                stability=tracker.stability,
            )
            idx_tip    = tracker.fingertip(1)
            pen_point  = tracker.thumb_index_mid()
            place_pt   = tracker.thumb_middle_mid()
        else:
            gesture.reset()
            tracker.reset_filters()
            action    = Action.IDLE
            idx_tip   = None
            pen_point = None
            place_pt  = None
            trail.clear()
            laser_tr.clear()
            if drawing:
                canvas.end_stroke()
                drawing = False
            if placing:
                doc_mgr.release()
                placing = False

        # -- Swipe detection --
        if found:
            swipe = gesture.detect_swipe(
                tracker.hand_velocity(), tracker.hand_speed()
            )
            gesture.update_confidence(tracker.ml_confidence)
        else:
            swipe = SwipeAction.NONE

        if not portal.is_visible and not show_help:
            if swipe == SwipeAction.LEFT:
                canvas.undo()
                flash("Undo")
            elif swipe == SwipeAction.RIGHT:
                canvas.redo()
                flash("Redo")

        # -- VR File Portal interaction --
        if portal.is_visible:
            p_cursor = idx_tip if found else None
            # Use pinch state machine: tap or pinch = interact
            p_pinch = found and (tracker.is_pinched or tracker.is_tap)

            # Mouse overrides: position + left-click acts as cursor+pinch
            if mouse.pos is not None:
                p_cursor = mouse.pos if p_cursor is None else p_cursor
            if mouse.left_clicked:
                p_cursor = mouse.pos
                p_pinch = True

            portal.update(p_cursor, p_pinch, t_now)

            result = portal.get_result()
            if result:
                card = doc_mgr.load_file(result, w // 4, h // 4)
                if card:
                    portal.add_recent(result)
                    flash(f"Loaded: {card.title}")
                    print(f"[Mirror Board VR] Loaded: {card.title}")
                else:
                    flash("Unsupported format")

            if drawing:
                canvas.end_stroke()
                drawing = False
            if placing:
                doc_mgr.release()
                placing = False
            if mouse_drawing:
                canvas.end_stroke()
                mouse_drawing = False
            if mouse_placing:
                doc_mgr.release()
                mouse_placing = False

        # -- Toolbar interaction (skip if help or portal showing) --
        elif not show_help:
            hover_tip = idx_tip if action in (
                Action.CURSOR, Action.SELECT, Action.IDLE) else None
            # Mouse hover: use mouse pos for toolbar hover when no hand
            mouse_in_tb = False
            if mouse.pos is not None:
                if hover_tip is None:
                    hover_tip = mouse.pos
                mouse_in_tb = toolbar.in_toolbar(mouse.pos[1])
            toolbar.update_hover(hover_tip)
            in_tb = idx_tip is not None and toolbar.in_toolbar(idx_tip[1])
            in_tb = in_tb or mouse_in_tb

            # Toolbar selection: hand SELECT/TAP or mouse click
            hand_tb_select = in_tb and (action == Action.SELECT or
                                         (found and tracker.is_tap))
            tb_select = hand_tb_select or (mouse_in_tb and mouse.left_clicked)

            if tb_select:
                sel = toolbar.try_select()
                if sel == "undo":
                    canvas.undo()
                elif sel == "redo":
                    canvas.redo()
                elif sel == "clear":
                    canvas.clear()
                    text_mgr.clear()
                    flash("Cleared")
                elif sel == "save":
                    bg = frame if toolbar.mirror_mode else None
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(save_dir, f"mirror_board_{ts}.png")
                    canvas.save_png(path, bg)
                    flash("Saved")
                    print(f"[Mirror Board VR] Saved to {path}")
                elif sel == "load":
                    portal.open()
                elif sel == "interaction_mode":
                    mn = toolbar.interaction_mode.name.title()
                    flash(f"{mn} Mode")
                    print(f"[Mirror Board VR] -> {mn} Mode")
                elif sel == "display_mode":
                    dn = "Mirror" if toolbar.mirror_mode else "Whiteboard"
                    flash(dn)
                    print(f"[Mirror Board VR] -> {dn}")
            else:
                toolbar.tick_cooldown()

            # -- Canvas actions (gesture) --
            if not in_tb:
                # DRAW
                if action == Action.DRAW and pen_point is not None:
                    trail.add(pen_point)
                    laser_tr.clear()

                    tool = toolbar.active_tool
                    if tool == "laser":
                        laser_tr.add(pen_point)
                        if drawing:
                            canvas.end_stroke()
                            drawing = False
                    else:
                        is_eraser = tool == "eraser"
                        is_hl     = tool == "highlighter"

                        if not drawing:
                            canvas.begin_stroke(
                                toolbar.active_color,
                                toolbar.active_thickness,
                                is_eraser=is_eraser,
                                is_highlight=is_hl,
                            )
                            drawing = True

                        canvas.add_point(pen_point[0], pen_point[1])

                # ERASE
                elif action == Action.ERASE:
                    palm = tracker.palm_center()
                    if palm:
                        canvas.erase_at(palm[0], palm[1])
                    if drawing:
                        canvas.end_stroke()
                        drawing = False

                # PLACE (document movement)
                elif action == Action.PLACE and place_pt is not None:
                    if drawing:
                        canvas.end_stroke()
                        drawing = False

                    if not placing:
                        doc_mgr.grab(place_pt[0], place_pt[1])
                        placing = True
                    else:
                        doc_mgr.move_grabbed(place_pt[0], place_pt[1])

                # LASER
                elif action == Action.LASER:
                    if idx_tip:
                        laser_tr.add(idx_tip)
                    if drawing:
                        canvas.end_stroke()
                        drawing = False

                # CURSOR / IDLE / SELECT
                else:
                    if drawing:
                        canvas.end_stroke()
                        drawing = False
                    if pen_point and action == Action.CURSOR:
                        trail.add(pen_point)

            else:
                if drawing:
                    canvas.end_stroke()
                    drawing = False

            # Release PLACE if gesture changed
            if action != Action.PLACE and placing:
                doc_mgr.release()
                placing = False

            # -- Mouse canvas actions (independent of hand gestures) --
            mouse_on_canvas = (mouse.pos is not None
                               and not mouse_in_tb
                               and not portal.is_visible)

            # Mouse right-drag → erase
            if mouse.right_down and mouse_on_canvas:
                mx, my = mouse.pos
                canvas.erase_at(mx, my)
                if mouse_drawing:
                    canvas.end_stroke()
                    mouse_drawing = False
                if mouse_placing:
                    doc_mgr.release()
                    mouse_placing = False

            # Mouse left-drag → draw or place document
            elif mouse.left_down and mouse_on_canvas:
                mx, my = mouse.pos

                # If click landed on a document, drag it
                if mouse.left_clicked:
                    if doc_mgr.grab(mx, my):
                        mouse_placing = True

                if mouse_placing:
                    doc_mgr.move_grabbed(mx, my)
                else:
                    # Draw with active tool
                    tool = toolbar.active_tool
                    if tool == "laser":
                        laser_tr.add((mx, my))
                        trail.add((mx, my))
                    else:
                        is_eraser = tool == "eraser"
                        is_hl = tool == "highlighter"
                        if not mouse_drawing:
                            canvas.begin_stroke(
                                toolbar.active_color,
                                toolbar.active_thickness,
                                is_eraser=is_eraser,
                                is_highlight=is_hl,
                            )
                            mouse_drawing = True
                        canvas.add_point(mx, my)
                        trail.add((mx, my))
            else:
                # Mouse released
                if mouse_drawing:
                    canvas.end_stroke()
                    mouse_drawing = False
                if mouse_placing:
                    doc_mgr.release()
                    mouse_placing = False
        else:
            # Help is showing -- pause gesture actions
            toolbar.update_hover(None)
            if drawing:
                canvas.end_stroke()
                drawing = False
            if placing:
                doc_mgr.release()
                placing = False
            if mouse_drawing:
                canvas.end_stroke()
                mouse_drawing = False
            if mouse_placing:
                doc_mgr.release()
                mouse_placing = False

        # -- Compose output --
        if toolbar.mirror_mode:
            bg = frame.copy()
        else:
            bg = np.full((h, w, 3), config.WHITEBOARD_BG, dtype=np.uint8)
            draw_grid(bg)

        # Documents layer
        doc_mgr.render(bg)

        # Canvas composited on top
        output = canvas.composite(bg)

        # Text annotations
        text_mgr.render(output)

        # Hand skeleton
        if show_hand and found:
            tracker.draw_skeleton(output)

        # Debug overlay
        if show_debug and found:
            _draw_debug(output, tracker, gesture, action)

        # Gesture confidence bar
        if found and not show_help:
            draw_gesture_bar(output, tracker.ml_gesture,
                             tracker.ml_confidence, w)

        # Laser trail + glow
        laser_tr.draw(output)

        # Presence ring (animated pulse)
        active_pt = {
            Action.DRAW:   pen_point,
            Action.ERASE:  tracker.palm_center() if found else None,
            Action.PLACE:  place_pt,
            Action.LASER:  idx_tip,
            Action.SELECT: idx_tip,
            Action.CURSOR: idx_tip,
        }.get(action, idx_tip)
        draw_presence_ring(output, active_pt, action, t_now)

        # Cursor trail
        tc = (config.CURSOR_DRAW if action == Action.DRAW
              else config.CURSOR_IDLE)
        trail.draw(output, tc, max(2, toolbar.active_thickness // 3))

        # Cursor icon
        cursor_pos = pen_point if action == Action.DRAW else (
            place_pt if action == Action.PLACE else idx_tip
        )
        draw_cursor(output, cursor_pos, action, toolbar)

        # Mouse cursor indicator (when no hand detected)
        if not found and mouse.pos is not None:
            mx, my = mouse.pos
            mc = (200, 200, 200)
            if mouse.left_down:
                mc = config.CURSOR_DRAW
            elif mouse.right_down:
                mc = (80, 80, 255)
            cv2.circle(output, (mx, my), 8, mc, 1, cv2.LINE_AA)
            cv2.line(output, (mx - 12, my), (mx + 12, my), mc, 1, cv2.LINE_AA)
            cv2.line(output, (mx, my - 12), (mx, my + 12), mc, 1, cv2.LINE_AA)

        # Toolbar
        toolbar.render(output)

        # VR File Portal
        if portal.is_visible:
            portal.render(output, t_now)

        # Status bar
        draw_status_bar(output, toolbar, action, w, h, cur_fps, doc_mgr,
                        canvas.stroke_count)

        # Notification
        draw_notification(output, w, h)

        # Startup banner
        draw_startup_banner(output, w, h)
        
        # First-time user gesture hint (after startup banner fades)
        if not first_run_hint_shown and time.time() > _startup_end + 1.0:
            if not found and mouse.pos is None:
                if first_run_hint_time == 0.0:
                    first_run_hint_time = time.time()
                hint_age = time.time() - first_run_hint_time
                if hint_age < 5.0:  # Show for 5 seconds
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    hint_text = "Show your hand to begin"
                    (tw, th), _ = cv2.getTextSize(hint_text, font, 0.50, 1)
                    hint_y = h // 2 + 80
                    hint_alpha = 0.6 * (1.0 - min(1.0, hint_age / 5.0))
                    ov_hint = output.copy()
                    rounded_rect(ov_hint, (w // 2 - tw // 2 - 20, hint_y - th - 8),
                                  (w // 2 + tw // 2 + 20, hint_y + 8),
                                  (20, 20, 28), -1, 8)
                    cv2.addWeighted(ov_hint, hint_alpha, output, 1 - hint_alpha, 0, output)
                    hint_color = tuple(int(c * hint_alpha) for c in (200, 200, 220))
                    cv2.putText(output, hint_text, (w // 2 - tw // 2, hint_y),
                                font, 0.50, hint_color, 1, cv2.LINE_AA)
                else:
                    first_run_hint_shown = True
            else:
                first_run_hint_shown = True

        # Help overlay (on top of everything)
        if show_help:
            draw_help_overlay(output, w, h)

        # -- Show --
        cv2.imshow(config.WINDOW_NAME, output)

        # -- Keys --
        raw_key = cv2.waitKey(1)
        key = raw_key & 0xFF

        if key == ord("q") or key == 27:            # Q / Esc
            break

        elif key == ord("?") or key == 0:           # ? or F1 (approx)
            show_help = not show_help

        elif show_help:
            # Any other key closes help
            show_help = False

        elif key == 9:                              # Tab
            toolbar.toggle_mode()
            mn = toolbar.interaction_mode.name.title()
            flash(f"{mn} Mode")
            print(f"[Mirror Board VR] -> {mn} Mode")

        elif key == ord("m"):
            toolbar.mirror_mode = not toolbar.mirror_mode
            dn = "Mirror" if toolbar.mirror_mode else "Whiteboard"
            flash(dn)

        elif key == ord("l") or key == ord("o"):
            if portal.is_visible:
                portal.close()
            else:
                portal.open()

        elif key == ord("t"):                       # Text annotation
            text = open_text_dialog()
            if text:
                # Place at last cursor position, or center
                tx, ty = w // 2, h // 2
                if idx_tip:
                    tx, ty = idx_tip
                text_mgr.add(text, tx, ty, toolbar.active_color)
                flash(f"Text: {text[:20]}")

        elif key == ord("s"):
            bg_save = frame if toolbar.mirror_mode else None
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(save_dir, f"mirror_board_{ts}.png")
            canvas.save_png(path, bg_save)
            flash("Saved")
            print(f"[Mirror Board VR] Saved to {path}")

        elif key == ord("c"):
            canvas.clear()
            text_mgr.clear()
            flash("Cleared")

        elif key == ord("h"):
            show_hand = not show_hand

        elif key == ord("d"):
            show_debug = not show_debug

        elif key == 26:                             # Ctrl+Z
            canvas.undo()

        elif key == 25:                             # Ctrl+Y
            canvas.redo()

        # Delete key -- remove top document
        # raw_key is used because Delete is an extended key;
        # key == 255 was wrong (matches "no key pressed": -1 & 0xFF).
        elif raw_key == 3014656 or raw_key == 2949120 or key == 8:
            if doc_mgr.remove_top():
                flash("Document removed")

        # + / = scale up document
        elif key == ord("+") or key == ord("="):
            doc_mgr.scale_top(0.1)

        # - scale down document
        elif key == ord("-") or key == ord("_"):
            doc_mgr.scale_top(-0.1)

        # Page navigation
        elif key == 73 or key == ord("["):           # PgUp / [
            for card in reversed(doc_mgr.cards):
                if card.total_pages > 1:
                    doc_mgr.prev_page(card)
                    flash(f"Page {card.page + 1}/{card.total_pages}")
                    break
        elif key == 81 or key == ord("]"):           # PgDn / ]
            for card in reversed(doc_mgr.cards):
                if card.total_pages > 1:
                    doc_mgr.next_page(card)
                    flash(f"Page {card.page + 1}/{card.total_pages}")
                    break

    # -- Cleanup --
    tracker.release()
    cap.release()
    cv2.destroyAllWindows()
    print("[Mirror Board VR] Closed.")


if __name__ == "__main__":
    main()
