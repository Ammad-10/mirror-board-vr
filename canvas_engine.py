"""
Mirror Board VR — Canvas Engine
==================================
Professional-grade drawing surface with:

  * Catmull-Rom spline interpolation (smooth curves)
  * Velocity-based pressure simulation  (natural pen feel)
  * Variable-width stroke rendering     (tapered lines)
  * Highlighter with alpha blending
  * Stroke-based unlimited undo / redo
  * Multi-layer compositing  (bg → documents → highlight → opaque)
  * Export to PNG
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np

import config


# ============================================================
# Catmull-Rom Spline
# ============================================================

def catmull_rom_segment(
    p0: tuple, p1: tuple, p2: tuple, p3: tuple,
    n: int = 4,
) -> list[tuple[int, int]]:
    """Interpolate *n* points between p1 and p2 on a Catmull-Rom spline."""
    pts: list[tuple[int, int]] = []
    for i in range(n):
        t = i / n
        t2 = t * t
        t3 = t2 * t

        x = 0.5 * (
            (2 * p1[0])
            + (-p0[0] + p2[0]) * t
            + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
        )
        y = 0.5 * (
            (2 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
        )
        pts.append((int(round(x)), int(round(y))))
    return pts


def smooth_points(
    raw: list[tuple[int, int]], resolution: int = 4,
) -> list[tuple[int, int]]:
    """Apply Catmull-Rom to a full list of raw points."""
    if len(raw) < 3:
        return list(raw)

    # Pad start / end by mirroring
    padded = [raw[0]] + list(raw) + [raw[-1]]
    result: list[tuple[int, int]] = []
    for i in range(len(padded) - 3):
        seg = catmull_rom_segment(
            padded[i], padded[i + 1], padded[i + 2], padded[i + 3],
            resolution,
        )
        result.extend(seg)
    result.append(raw[-1])
    return result


# ============================================================
# Stroke Tapering  —  natural pen start / end
# ============================================================

def apply_taper(
    thicknesses: list[int],
    taper_len: int = config.TAPER_LENGTH,
    min_factor: float = config.TAPER_MIN_FACTOR,
) -> list[int]:
    """Apply tapering to the first and last *taper_len* thickness values.

    Creates a natural pen-down / pen-up feel by thinning the stroke at
    both ends.  The taper curve is quadratic (eased) for smooth transition.
    """
    if not config.TAPER_ENABLED or len(thicknesses) < 4:
        return thicknesses

    n = len(thicknesses)
    out = list(thicknesses)
    tl = min(taper_len, n // 3)  # don't taper more than 1/3 of stroke

    for i in range(tl):
        # Quadratic ease-in: t goes from 0..1 over taper region
        t = (i + 1) / (tl + 1)
        factor = min_factor + (1.0 - min_factor) * (t * t)
        # Start taper
        out[i] = max(1, int(out[i] * factor))
        # End taper
        j = n - 1 - i
        if j > i:  # avoid double-taper on very short strokes
            out[j] = max(1, int(out[j] * factor))

    return out


# ============================================================
# Pressure Simulator
# ============================================================

class PressureState:
    """Map finger velocity → pen pressure → thickness multiplier."""

    def __init__(self):
        self._last_pt: tuple[int, int] | None = None
        self._factor: float = 1.0     # current multiplier

    def update(self, pt: tuple[int, int]) -> float:
        """Feed a new point; returns the thickness *multiplier*."""
        if self._last_pt is None:
            self._last_pt = pt
            return 1.0

        dx = pt[0] - self._last_pt[0]
        dy = pt[1] - self._last_pt[1]
        speed = math.sqrt(dx * dx + dy * dy)
        self._last_pt = pt

        lo = config.PRESSURE_SPEED_MIN
        hi = config.PRESSURE_SPEED_MAX
        t = max(0.0, min(1.0, (speed - lo) / (hi - lo)))   # 0 = slow, 1 = fast
        target = config.PRESSURE_MAX_FACTOR * (1.0 - t) + config.PRESSURE_MIN_FACTOR * t

        # Smooth with EMA
        a = config.PRESSURE_SMOOTHING
        self._factor = a * target + (1.0 - a) * self._factor
        return self._factor

    def reset(self) -> None:
        self._last_pt = None
        self._factor = 1.0


# ============================================================
# Stroke
# ============================================================

class Stroke:
    """One continuous pen-down → pen-up segment."""

    __slots__ = (
        "raw_points", "raw_thicknesses",
        "color", "base_thickness",
        "is_eraser", "is_highlight",
    )

    def __init__(
        self,
        color: tuple,
        base_thickness: int,
        is_eraser: bool = False,
        is_highlight: bool = False,
    ):
        self.raw_points:     list[tuple[int, int]] = []
        self.raw_thicknesses: list[int]             = []
        self.color           = color
        self.base_thickness  = base_thickness
        self.is_eraser       = is_eraser
        self.is_highlight    = is_highlight


# ============================================================
# Variable-width rendering helpers
# ============================================================

def _draw_variable_segment(
    canvas: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    t1: int,
    t2: int,
    color: tuple,
) -> None:
    """Draw a line from p1→p2 with linearly varying width (t1→t2)."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length < 0.5:
        return

    r1 = max(0.5, t1 / 2.0)
    r2 = max(0.5, t2 / 2.0)

    # For thin lines (< 3px) just use cv2.line  — faster & looks fine
    if r1 < 1.5 and r2 < 1.5:
        avg = max(1, int((t1 + t2) / 2))
        cv2.line(canvas, p1, p2, color, avg, cv2.LINE_AA)
        return

    # Perpendicular unit vector
    nx = -dy / length
    ny =  dx / length

    pts = np.array([
        [int(p1[0] + nx * r1), int(p1[1] + ny * r1)],
        [int(p2[0] + nx * r2), int(p2[1] + ny * r2)],
        [int(p2[0] - nx * r2), int(p2[1] - ny * r2)],
        [int(p1[0] - nx * r1), int(p1[1] - ny * r1)],
    ], dtype=np.int32)

    cv2.fillConvexPoly(canvas, pts, color, cv2.LINE_AA)
    # Round caps
    cv2.circle(canvas, p1, int(r1), color, -1, cv2.LINE_AA)
    cv2.circle(canvas, p2, int(r2), color, -1, cv2.LINE_AA)


def _draw_variable_segment_hl(
    canvas_bgra: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    t1: int,
    t2: int,
    color_bgra: tuple,
) -> None:
    """Same as _draw_variable_segment but on a BGRA canvas."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length < 0.5:
        return

    r1 = max(0.5, t1 / 2.0)
    r2 = max(0.5, t2 / 2.0)

    if r1 < 1.5 and r2 < 1.5:
        avg = max(1, int((t1 + t2) / 2))
        cv2.line(canvas_bgra, p1, p2, color_bgra, avg, cv2.LINE_AA)
        return

    nx = -dy / length
    ny =  dx / length

    pts = np.array([
        [int(p1[0] + nx * r1), int(p1[1] + ny * r1)],
        [int(p2[0] + nx * r2), int(p2[1] + ny * r2)],
        [int(p2[0] - nx * r2), int(p2[1] - ny * r2)],
        [int(p1[0] - nx * r1), int(p1[1] - ny * r1)],
    ], dtype=np.int32)

    cv2.fillConvexPoly(canvas_bgra, pts, color_bgra, cv2.LINE_AA)
    cv2.circle(canvas_bgra, p1, int(r1), color_bgra, -1, cv2.LINE_AA)
    cv2.circle(canvas_bgra, p2, int(r2), color_bgra, -1, cv2.LINE_AA)


# ============================================================
# Canvas Engine
# ============================================================

class CanvasEngine:
    """Multi-layer drawing surface with smooth strokes."""

    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height

        # Opaque strokes (BGR)
        self.canvas    = np.zeros((height, width, 3), dtype=np.uint8)
        # Highlight layer (BGRA)
        self.highlight = np.zeros((height, width, 4), dtype=np.uint8)

        self._strokes: list[Stroke] = []
        self._redo:    list[Stroke] = []
        self._cur:     Stroke | None = None
        self._prev_pt: tuple[int, int] | None = None
        self._pressure = PressureState()

    # ── Stroke lifecycle ─────────────────────────────────────

    def begin_stroke(
        self,
        color: tuple,
        thickness: int,
        is_eraser: bool = False,
        is_highlight: bool = False,
    ) -> None:
        self._cur = Stroke(color, thickness, is_eraser, is_highlight)
        self._prev_pt = None
        self._pressure.reset()

    def add_point(self, x: int, y: int) -> None:
        if self._cur is None:
            return

        pt = (x, y)

        # Dead zone
        if self._prev_pt is not None:
            dx = x - self._prev_pt[0]
            dy = y - self._prev_pt[1]
            if dx * dx + dy * dy < config.MIN_DRAW_DISTANCE ** 2:
                return

        # Pressure-based thickness
        factor = self._pressure.update(pt)
        if config.PRESSURE_ENABLED and not self._cur.is_eraser:
            thick = max(1, int(self._cur.base_thickness * factor))
        else:
            thick = self._cur.base_thickness

        self._cur.raw_points.append(pt)
        self._cur.raw_thicknesses.append(thick)

        # Live rendering
        self._live_render(pt, thick)
        self._prev_pt = pt

    def end_stroke(self) -> None:
        if self._cur is not None and len(self._cur.raw_points) > 0:
            self._strokes.append(self._cur)
            self._redo.clear()
        self._cur = None
        self._prev_pt = None

    # ── Live rendering ───────────────────────────────────────

    def _live_render(self, pt: tuple[int, int], thick: int) -> None:
        """Incrementally render the latest segment while drawing."""
        stroke = self._cur
        if stroke is None:
            return

        if stroke.is_eraser:
            cv2.circle(self.canvas, pt, config.ERASER_RADIUS, (0, 0, 0), -1)
            cv2.circle(self.highlight, pt, config.ERASER_RADIUS, (0, 0, 0, 0), -1)
            return

        prev = self._prev_pt
        if prev is None:
            # First point — dot
            if stroke.is_highlight:
                a = int(config.HIGHLIGHTER_ALPHA * 255)
                cv2.circle(self.highlight, pt, thick // 2,
                           stroke.color + (a,), -1, cv2.LINE_AA)
            else:
                cv2.circle(self.canvas, pt, thick // 2,
                           stroke.color, -1, cv2.LINE_AA)
            return

        prev_thick = self._cur.raw_thicknesses[-2] if len(self._cur.raw_thicknesses) >= 2 else thick

        if stroke.is_highlight:
            a = int(config.HIGHLIGHTER_ALPHA * 255)
            _draw_variable_segment_hl(
                self.highlight, prev, pt, prev_thick, thick,
                stroke.color + (a,),
            )
        else:
            _draw_variable_segment(
                self.canvas, prev, pt, prev_thick, thick,
                stroke.color,
            )

    # ── Erasing ──────────────────────────────────────────────

    def erase_at(self, x: int, y: int) -> None:
        cv2.circle(self.canvas, (x, y), config.ERASER_RADIUS, (0, 0, 0), -1)
        cv2.circle(self.highlight, (x, y), config.ERASER_RADIUS, (0, 0, 0, 0), -1)

    # ── Undo / Redo ──────────────────────────────────────────

    def undo(self) -> bool:
        if not self._strokes:
            return False
        self._redo.append(self._strokes.pop())
        self._rebuild()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._strokes.append(self._redo.pop())
        self._rebuild()
        return True

    def clear(self) -> None:
        self.canvas[:]    = 0
        self.highlight[:] = 0
        self._strokes.clear()
        self._redo.clear()
        self._cur     = None
        self._prev_pt = None

    # ── Rebuild (undo/redo) ──────────────────────────────────

    def _rebuild(self) -> None:
        """Re-render all strokes — applies Catmull-Rom for smooth curves."""
        self.canvas[:]    = 0
        self.highlight[:] = 0

        for stroke in self._strokes:
            if stroke.is_eraser:
                for pt in stroke.raw_points:
                    cv2.circle(self.canvas, pt, config.ERASER_RADIUS,
                               (0, 0, 0), -1)
                    cv2.circle(self.highlight, pt, config.ERASER_RADIUS,
                               (0, 0, 0, 0), -1)
                continue

            rp = stroke.raw_points
            rt = stroke.raw_thicknesses
            if len(rp) < 2:
                if rp:
                    if stroke.is_highlight:
                        a = int(config.HIGHLIGHTER_ALPHA * 255)
                        cv2.circle(self.highlight, rp[0],
                                   stroke.base_thickness // 2,
                                   stroke.color + (a,), -1, cv2.LINE_AA)
                    else:
                        cv2.circle(self.canvas, rp[0],
                                   stroke.base_thickness // 2,
                                   stroke.color, -1, cv2.LINE_AA)
                continue

            # Smooth via Catmull-Rom
            if config.STROKE_SMOOTHING and len(rp) >= 3:
                sp = smooth_points(rp, config.SPLINE_RESOLUTION)
                # Interpolate thicknesses to match
                st = np.interp(
                    np.linspace(0, 1, len(sp)),
                    np.linspace(0, 1, len(rt)),
                    rt,
                ).astype(int).tolist()
            else:
                sp = rp
                st = rt

            # Apply tapering for natural pen feel
            st = apply_taper(st)

            for i in range(1, len(sp)):
                if stroke.is_highlight:
                    a = int(config.HIGHLIGHTER_ALPHA * 255)
                    _draw_variable_segment_hl(
                        self.highlight, sp[i - 1], sp[i],
                        st[i - 1], st[i],
                        stroke.color + (a,),
                    )
                else:
                    _draw_variable_segment(
                        self.canvas, sp[i - 1], sp[i],
                        st[i - 1], st[i],
                        stroke.color,
                    )

    # ── Compositing ──────────────────────────────────────────

    def composite(self, background: np.ndarray) -> np.ndarray:
        """Layer stack: bg → highlight → opaque.  Returns new image."""
        out = background.copy()

        # 1) Highlight layer (BGRA → blend)
        alpha_ch = self.highlight[:, :, 3]
        if np.any(alpha_ch > 0):
            alpha = alpha_ch[:, :, np.newaxis].astype(np.float32) / 255.0
            bgr_hl = self.highlight[:, :, :3].astype(np.float32)
            out = (out.astype(np.float32) * (1.0 - alpha) +
                   bgr_hl * alpha).astype(np.uint8)

        # 2) Opaque canvas
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg_part = cv2.bitwise_and(out, out, mask=mask_inv)
        fg_part = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        out = cv2.add(bg_part, fg_part)

        return out

    # ── Save ─────────────────────────────────────────────────

    def save_png(self, path: str, background: np.ndarray | None = None) -> bool:
        if background is not None:
            img = self.composite(background)
        else:
            bg = np.full((self.h, self.w, 3), config.WHITEBOARD_BG, dtype=np.uint8)
            img = self.composite(bg)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return cv2.imwrite(path, img)

    # ── Properties ───────────────────────────────────────────

    @property
    def stroke_count(self) -> int:
        return len(self._strokes)

    @property
    def can_undo(self) -> bool:
        return len(self._strokes) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo) > 0

    # ── Grid rendering ───────────────────────────────────────

    @staticmethod
    def draw_grid(canvas: np.ndarray) -> None:
        """Draw a subtle dot grid on the whiteboard background.

        Only call this in Whiteboard mode, BEFORE compositing strokes.
        """
        if not config.GRID_ENABLED:
            return
        h, w = canvas.shape[:2]
        sp = config.GRID_SPACING
        r = config.GRID_DOT_RADIUS
        c = config.GRID_COLOR
        for y in range(sp, h, sp):
            for x in range(sp, w, sp):
                cv2.circle(canvas, (x, y), r, c, -1, cv2.LINE_AA)
