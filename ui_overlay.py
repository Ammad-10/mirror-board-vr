"""
Mirror Board VR — UI Overlay
===============================
VR-style glass-morphism toolbar with:

  * Mode toggle (Manual / Gesture) with coloured badge
  * Tools: Pen, Eraser, Highlighter, Laser
  * 10-colour palette, 5 brush sizes
  * Undo / Redo / Clear / Save / Load actions
  * Display-mode toggle (Mirror / Whiteboard)
  * Rounded buttons, hover glow, active accent, tooltips
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field

import config
from config import InteractionMode


# ============================================================
# Rounded rect
# ============================================================

def rounded_rect(img, pt1, pt2, color, thickness=-1, radius=12):
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, abs(x2 - x1) // 2, abs(y2 - y1) // 2)
    if r < 1:
        cv2.rectangle(img, pt1, pt2, color, thickness)
        return
    if thickness == -1:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)


# ============================================================
# Vector icons
# ============================================================

def _ico_pen(img, cx, cy, c, s=16):
    pts = np.array([
        [cx - s // 2, cy + s // 2], [cx - s // 3, cy - s // 4],
        [cx + s // 3, cy - s // 2], [cx + s // 2, cy - s // 3],
        [cx, cy + s // 6],
    ], np.int32)
    cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
    cv2.circle(img, (cx - s // 2, cy + s // 2), 2, c, -1, cv2.LINE_AA)


def _ico_eraser(img, cx, cy, c, s=16):
    w, h = s, s // 2
    pts = np.array([
        [cx - w // 2, cy + h // 2], [cx - w // 3, cy - h],
        [cx + w // 2, cy - h], [cx + w // 3, cy + h // 2],
    ], np.int32)
    cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
    cv2.line(img, (cx - w // 2 + 2, cy + h // 2),
             (cx + w // 3 + 1, cy + h // 2), (85, 85, 105), 2, cv2.LINE_AA)


def _ico_highlight(img, cx, cy, c, s=16):
    cv2.rectangle(img, (cx - s // 3, cy - s // 2),
                  (cx + s // 3, cy + s // 4), c, 2, cv2.LINE_AA)
    for yy in range(cy - s // 2 + 3, cy + s // 4, 3):
        cv2.line(img, (cx - s // 3 + 2, yy), (cx + s // 3 - 2, yy),
                 c, 1, cv2.LINE_AA)
    pts = np.array([
        [cx - s // 3, cy + s // 4],
        [cx + s // 3, cy + s // 4],
        [cx, cy + s // 2],
    ], np.int32)
    cv2.fillPoly(img, [pts], c, cv2.LINE_AA)


def _ico_laser(img, cx, cy, c, s=16):
    """Laser pointer icon — dot with radiating lines."""
    cv2.circle(img, (cx, cy), 4, c, -1, cv2.LINE_AA)
    for angle in range(0, 360, 45):
        import math
        rad = math.radians(angle)
        x1 = int(cx + 6 * math.cos(rad))
        y1 = int(cy + 6 * math.sin(rad))
        x2 = int(cx + s // 2 * math.cos(rad))
        y2 = int(cy + s // 2 * math.sin(rad))
        cv2.line(img, (x1, y1), (x2, y2), c, 1, cv2.LINE_AA)


def _ico_undo(img, cx, cy, c, s=14):
    cv2.ellipse(img, (cx + 2, cy), (s // 2, s // 2), 0, 180, 360,
                c, 2, cv2.LINE_AA)
    ax = cx - s // 2 + 2
    cv2.line(img, (ax, cy), (ax + 5, cy - 5), c, 2, cv2.LINE_AA)
    cv2.line(img, (ax, cy), (ax + 5, cy + 4), c, 2, cv2.LINE_AA)


def _ico_redo(img, cx, cy, c, s=14):
    cv2.ellipse(img, (cx - 2, cy), (s // 2, s // 2), 0, 180, 0,
                c, 2, cv2.LINE_AA)
    ax = cx + s // 2 - 2
    cv2.line(img, (ax, cy), (ax - 5, cy - 5), c, 2, cv2.LINE_AA)
    cv2.line(img, (ax, cy), (ax - 5, cy + 4), c, 2, cv2.LINE_AA)


def _ico_clear(img, cx, cy, c, s=14):
    x1, y1 = cx - s // 2, cy - s // 3
    x2, y2 = cx + s // 2, cy + s // 2
    cv2.rectangle(img, (x1 + 2, y1 + 2), (x2 - 2, y2), c, 2, cv2.LINE_AA)
    cv2.line(img, (x1 - 1, y1), (x2 + 1, y1), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - 3, y1), (cx - 3, y1 - 4), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx + 3, y1), (cx + 3, y1 - 4), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - 3, y1 - 4), (cx + 3, y1 - 4), c, 2, cv2.LINE_AA)
    for dx in (-3, 0, 3):
        cv2.line(img, (cx + dx, y1 + 6), (cx + dx, y2 - 3),
                 c, 1, cv2.LINE_AA)


def _ico_save(img, cx, cy, c, s=14):
    cv2.rectangle(img, (cx - s // 2, cy - s // 2),
                  (cx + s // 2, cy + s // 2), c, 2, cv2.LINE_AA)
    cv2.rectangle(img, (cx - s // 4, cy - s // 2),
                  (cx + s // 4, cy - s // 6), c, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - s // 3, cy + s // 6),
                  (cx + s // 3, cy + s // 2), c, 1, cv2.LINE_AA)


def _ico_load(img, cx, cy, c, s=14):
    """Folder / open-file icon."""
    cv2.rectangle(img, (cx - s // 2, cy - s // 4),
                  (cx + s // 2, cy + s // 2), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - s // 2, cy - s // 4),
             (cx - s // 4, cy - s // 2), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - s // 4, cy - s // 2),
             (cx + s // 6, cy - s // 2), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx + s // 6, cy - s // 2),
             (cx + s // 3, cy - s // 4), c, 2, cv2.LINE_AA)


def _ico_display(img, cx, cy, c, is_mirror, s=14):
    if is_mirror:
        cv2.rectangle(img, (cx - s // 2, cy - s // 3),
                      (cx + s // 4, cy + s // 3), c, 2, cv2.LINE_AA)
        pts = np.array([
            [cx + s // 4, cy - s // 4], [cx + s // 2 + 2, cy - s // 2 + 2],
            [cx + s // 2 + 2, cy + s // 2 - 2], [cx + s // 4, cy + s // 4],
        ], np.int32)
        cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (cx - s // 2, cy - s // 3),
                      (cx + s // 2, cy + s // 3), c, 2, cv2.LINE_AA)
        cv2.line(img, (cx - s // 3, cy), (cx + s // 3, cy),
                 c, 1, cv2.LINE_AA)


# ============================================================
# ToolButton
# ============================================================

@dataclass
class ToolButton:
    label: str
    x: int
    y: int
    w: int
    h: int
    color_swatch: tuple | None = None
    size_value: int | None = None
    action: str = ""
    icon_func: object = None
    is_active: bool = False
    tooltip: str = ""
    _hover: bool = field(default=False, repr=False)

    def contains_abs(self, px: int, py: int, offset_x: int) -> bool:
        bx = self.x + offset_x
        return bx <= px <= bx + self.w and self.y <= py <= self.y + self.h


# ============================================================
# Toolbar
# ============================================================

class Toolbar:

    def __init__(self, frame_w: int):
        self.frame_w = frame_w
        self.buttons: list[ToolButton] = []
        self._cooldown = 0
        self._hovered: ToolButton | None = None
        self._hover_frames = 0
        self._offset_x = 0

        # State
        self.active_tool: str = "pen"
        self.active_color: tuple = config.DEFAULT_COLOR
        self.active_thickness: int = config.DEFAULT_THICKNESS
        self.mirror_mode: bool = config.MIRROR_MODE
        self.interaction_mode: InteractionMode = config.DEFAULT_INTERACTION_MODE

        self._mode_btn: ToolButton | None = None
        self._build()

    # ── Build ────────────────────────────────────────────────

    def _build(self):
        h = config.TOOLBAR_HEIGHT
        m = config.TOOLBAR_MARGIN
        pad = 4
        bh = h - 2 * m
        x = m + pad

        def add(w, **kw) -> ToolButton:
            nonlocal x
            b = ToolButton(label="", x=x, y=m, w=w, h=bh, **kw)
            self.buttons.append(b)
            x += w + pad
            return b

        # 1) Mode toggle
        self._mode_btn = add(54, action="interaction_mode", tooltip="Gesture")
        self._mode_btn.is_active = True
        x += 6

        # 2) Tools
        pen_b = add(42, action="pen", icon_func=_ico_pen, tooltip="Pen")
        pen_b.is_active = True
        add(42, action="eraser", icon_func=_ico_eraser, tooltip="Eraser")
        add(42, action="highlighter", icon_func=_ico_highlight, tooltip="Highlight")
        add(42, action="laser", icon_func=_ico_laser, tooltip="Laser")
        x += 6

        # 3) Colours
        for name, bgr in config.COLORS.items():
            b = add(24, action="color", color_swatch=bgr, tooltip=name)
            if bgr == config.DEFAULT_COLOR:
                b.is_active = True
        x += 6

        # 4) Sizes
        for label, thickness in config.BRUSH_SIZES.items():
            b = add(26, action="size", size_value=thickness, tooltip=label)
            if thickness == config.DEFAULT_THICKNESS:
                b.is_active = True
        x += 6

        # 5) Actions
        add(36, action="load", icon_func=_ico_load, tooltip="Load")
        add(36, action="undo", icon_func=_ico_undo, tooltip="Undo")
        add(36, action="redo", icon_func=_ico_redo, tooltip="Redo")
        add(36, action="clear", icon_func=_ico_clear, tooltip="Clear")
        add(36, action="save", icon_func=_ico_save, tooltip="Save")
        x += 6

        # 6) Display mode
        add(42, action="display_mode", tooltip="Mirror")

    # ── Render ───────────────────────────────────────────────

    def render(self, frame: np.ndarray) -> None:
        h = config.TOOLBAR_HEIGHT
        last = self.buttons[-1]
        total_w = last.x + last.w + config.TOOLBAR_MARGIN
        self._offset_x = ox = (self.frame_w - total_w) // 2

        bx1 = max(0, ox - config.TOOLBAR_MARGIN)
        bx2 = min(self.frame_w, ox + total_w + config.TOOLBAR_MARGIN)

        # Glass background
        ov = frame.copy()
        rounded_rect(ov, (bx1, 2), (bx2, h - 2),
                      config.TOOLBAR_BG, -1, config.TOOLBAR_CORNER_RADIUS)
        cv2.line(ov, (bx1 + config.TOOLBAR_CORNER_RADIUS, 3),
                 (bx2 - config.TOOLBAR_CORNER_RADIUS, 3),
                 (50, 50, 60), 1, cv2.LINE_AA)
        cv2.addWeighted(ov, config.TOOLBAR_BG_ALPHA, frame,
                        1 - config.TOOLBAR_BG_ALPHA, 0, frame)

        for btn in self.buttons:
            ax1 = btn.x + ox
            ay1 = btn.y
            ax2 = ax1 + btn.w
            ay2 = ay1 + btn.h
            cx = (ax1 + ax2) // 2
            cy = (ay1 + ay2) // 2

            # Active BG
            if btn.is_active and btn.action in (
                    "pen", "eraser", "highlighter", "laser"):
                rounded_rect(frame, (ax1, ay1), (ax2, ay2),
                              config.TOOLBAR_ACTIVE_BG, -1, 7)

            # Hover glow (Apple VR-style enhanced feedback)
            if btn._hover:
                ov2 = frame.copy()
                # Multi-layer glow for depth
                rounded_rect(ov2, (ax1 - 2, ay1 - 2), (ax2 + 2, ay2 + 2),
                              config.TOOLBAR_HOVER, -1, 10)
                cv2.addWeighted(ov2, 0.65, frame, 0.35, 0, frame)
                # Outer subtle glow
                ov3 = frame.copy()
                rounded_rect(ov3, (ax1 - 3, ay1 - 3), (ax2 + 3, ay2 + 3),
                              tuple(int(c * 0.4) for c in config.TOOLBAR_HOVER), 1, 11)
                cv2.addWeighted(ov3, 0.3, frame, 0.7, 0, frame)

            # Content
            if btn.action == "interaction_mode":
                self._render_mode_btn(frame, btn, ax1, ay1, ax2, ay2, cx, cy)
            elif btn.action == "display_mode":
                ic = (config.TOOLBAR_ICON_ACTIVE
                      if btn._hover else config.TOOLBAR_ICON)
                _ico_display(frame, cx, cy, ic, self.mirror_mode)
            elif btn.color_swatch is not None:
                r = min(btn.w, btn.h) // 2 - 3
                cv2.circle(frame, (cx, cy), r, btn.color_swatch,
                           -1, cv2.LINE_AA)
                bc = (config.TOOLBAR_ACCENT
                      if btn.is_active else (75, 75, 85))
                bt = 2 if btn.is_active else 1
                cv2.circle(frame, (cx, cy), r + 1, bc, bt, cv2.LINE_AA)
            elif btn.size_value is not None:
                r = max(1, btn.size_value // 2)
                dc = (config.TOOLBAR_ICON_ACTIVE
                      if btn.is_active else config.TOOLBAR_ICON)
                cv2.circle(frame, (cx, cy), r, dc, -1, cv2.LINE_AA)
                if btn.is_active:
                    cv2.circle(frame, (cx, cy), r + 3,
                               config.TOOLBAR_ACCENT, 1, cv2.LINE_AA)
            elif btn.icon_func is not None:
                ic = (config.TOOLBAR_ICON_ACTIVE
                      if btn.is_active else config.TOOLBAR_ICON)
                btn.icon_func(frame, cx, cy, ic)

            # Active bottom accent
            if btn.is_active and btn.action in (
                "pen", "eraser", "highlighter", "laser", "color", "size"
            ):
                cv2.line(frame, (ax1 + 3, ay2 - 2), (ax2 - 3, ay2 - 2),
                         config.TOOLBAR_ACCENT, 2, cv2.LINE_AA)

        self._draw_seps(frame, ox)

        if (self._hovered and self._hovered.tooltip
                and self._hover_frames > 12):
            self._draw_tip(frame, self._hovered, ox)

    def _render_mode_btn(self, frame, btn, ax1, ay1, ax2, ay2, cx, cy):
        is_m = self.interaction_mode == InteractionMode.MANUAL
        bc = config.MODE_MANUAL_COLOR if is_m else config.MODE_GESTURE_COLOR
        tint = tuple(c // 5 + 18 for c in bc)
        rounded_rect(frame, (ax1, ay1), (ax2, ay2), tint, -1, 7)
        rounded_rect(frame, (ax1, ay1), (ax2, ay2), bc, 1, 7)
        letter = "M" if is_m else "G"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(letter, font, 0.55, 2)
        cv2.putText(frame, letter, (cx - tw // 2, cy + th // 2),
                    font, 0.55, bc, 2, cv2.LINE_AA)

    def _draw_seps(self, frame, ox):
        acts: list[int] = []
        prev_a = None
        for b in self.buttons:
            if b.action != prev_a:
                if prev_a is not None:
                    acts.append(b.x + ox - 2)
                prev_a = b.action
        m = config.TOOLBAR_MARGIN
        h = config.TOOLBAR_HEIGHT
        for sx in acts:
            cv2.line(frame, (sx, m + 6), (sx, h - m - 6),
                     config.TOOLBAR_SEPARATOR, 1, cv2.LINE_AA)

    def _draw_tip(self, frame, btn, ox):
        bx = btn.x + ox + btn.w // 2
        by = btn.y + btn.h + 8
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(btn.tooltip, font, 0.36, 1)
        ov = frame.copy()
        rounded_rect(ov, (bx - tw // 2 - 7, by - 3),
                      (bx + tw // 2 + 7, by + th + 7),
                      (12, 12, 18), -1, 4)
        cv2.addWeighted(ov, 0.88, frame, 0.12, 0, frame)
        cv2.putText(frame, btn.tooltip, (bx - tw // 2, by + th + 1),
                    font, 0.36, config.TOOLBAR_TEXT, 1, cv2.LINE_AA)

    # ── Hover / Select ───────────────────────────────────────

    def update_hover(self, tip: tuple[int, int] | None) -> ToolButton | None:
        for b in self.buttons:
            b._hover = False
        prev = self._hovered
        self._hovered = None

        if tip is None:
            self._hover_frames = 0
            return None

        fx, fy = tip
        if fy > config.TOOLBAR_HEIGHT + 8:
            self._hover_frames = 0
            return None

        for b in self.buttons:
            if b.contains_abs(fx, fy, self._offset_x):
                b._hover = True
                self._hovered = b
                self._hover_frames = (
                    (self._hover_frames + 1) if b is prev else 0
                )
                return b

        self._hover_frames = 0
        return None

    def try_select(self) -> str | None:
        if self._cooldown > 0:
            self._cooldown -= 1
            return None
        btn = self._hovered
        if btn is None:
            return None

        act = btn.action
        self._cooldown = config.TOOLBAR_SELECT_COOLDOWN

        if act in ("pen", "eraser", "highlighter", "laser"):
            self._set_tool(act)
        elif act == "color" and btn.color_swatch is not None:
            self._set_color(btn)
            self.active_color = btn.color_swatch
        elif act == "size" and btn.size_value is not None:
            self._set_size(btn)
            self.active_thickness = btn.size_value
        elif act == "interaction_mode":
            self.toggle_mode()
        elif act == "display_mode":
            self.mirror_mode = not self.mirror_mode
            btn.tooltip = "Mirror" if self.mirror_mode else "Board"

        return act

    def tick_cooldown(self):
        if self._cooldown > 0:
            self._cooldown -= 1

    def in_toolbar(self, y: int) -> bool:
        return y < config.TOOLBAR_HEIGHT + 8

    # ── Mode ─────────────────────────────────────────────────

    def toggle_mode(self):
        if self.interaction_mode == InteractionMode.MANUAL:
            self.interaction_mode = InteractionMode.GESTURE
        else:
            self.interaction_mode = InteractionMode.MANUAL
        if self._mode_btn:
            self._mode_btn.tooltip = (
                "Manual" if self.interaction_mode == InteractionMode.MANUAL
                else "Gesture"
            )

    # ── Internal ─────────────────────────────────────────────

    def _set_tool(self, name: str):
        self.active_tool = name
        for b in self.buttons:
            if b.action in ("pen", "eraser", "highlighter", "laser"):
                b.is_active = (b.action == name)

    def _set_color(self, active: ToolButton):
        for b in self.buttons:
            if b.action == "color":
                b.is_active = (b is active)

    def _set_size(self, active: ToolButton):
        for b in self.buttons:
            if b.action == "size":
                b.is_active = (b is active)
