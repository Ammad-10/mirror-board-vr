"""
Mirror Board VR — VR File Portal
===================================
Immersive virtual-reality-style file browser.

  * Animated portal expansion with glow / particle effects
  * Recent files with type detection & icons
  * Category filters  (All · PDF · Images)
  * Gesture navigation: point to hover, pinch to select
  * 3D glass-morphism styling with depth shadows
  * Smooth ease-out-back open / close transitions
  * Browse button falls back to OS file dialog
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

import config
from ui_overlay import rounded_rect


# ============================================================
# File entry
# ============================================================

@dataclass
class FileEntry:
    """A file tracked in the portal's recent list."""
    path: str
    name: str
    ext: str
    category: str          # "PDF" | "Image"
    last_used: float = 0.0

    @staticmethod
    def from_path(path: str) -> "FileEntry":
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        cat = "PDF" if ext == ".pdf" else "Image"
        return FileEntry(path=path, name=name, ext=ext,
                         category=cat, last_used=time.time())


# ============================================================
# VR File Portal
# ============================================================

class VRFilePortal:
    """Immersive VR-style file browser portal."""

    def __init__(self, frame_w: int, frame_h: int):
        self.frame_w = frame_w
        self.frame_h = frame_h

        # Animation state
        self.is_open: bool = False
        self._opening: bool = False
        self._closing: bool = False
        self._anim_t: float = 0.0       # 0 = closed, 1 = fully open
        self._open_start: float = 0.0

        # Content
        self.recent_files: list[FileEntry] = []
        self._category: str = "All"     # "All", "PDF", "Images"
        self._hovered_idx: int = -1     # -1 = nothing; -2 = browse btn
        self._hovered_cat: int = -1     # category tab index
        self._scroll_y: int = 0

        # Result (consumed by main loop)
        self._result_path: str | None = None

        # Particles
        self._particles: list[dict] = []
        self._last_particle_t: float = 0.0

    # ── Public API ──────────────────────────────────────────

    def open(self):
        """Open the portal with a scale-up animation."""
        if self.is_open:
            return
        self.is_open = True
        self._opening = True
        self._closing = False
        self._open_start = time.time()
        self._anim_t = 0.0
        self._result_path = None
        self._hovered_idx = -1
        self._hovered_cat = -1
        self._scroll_y = 0
        self._spawn_particles()

    def close(self):
        """Begin the close animation."""
        if not self.is_open:
            return
        self._closing = True
        self._opening = False

    def add_recent(self, path: str):
        """Track *path* as a recently used file."""
        self.recent_files = [f for f in self.recent_files if f.path != path]
        self.recent_files.insert(0, FileEntry.from_path(path))
        if len(self.recent_files) > config.PORTAL_RECENT_MAX:
            self.recent_files = self.recent_files[:config.PORTAL_RECENT_MAX]

    def get_result(self) -> str | None:
        """Consume and return the selected file path (None if none yet)."""
        r = self._result_path
        self._result_path = None
        return r

    @property
    def is_visible(self) -> bool:
        return self.is_open or self._anim_t > 0.01

    # ── Update ──────────────────────────────────────────────

    def update(self, cursor_pos: tuple[int, int] | None,
               is_pinch: bool, t: float):
        """Called each frame. Handles animation and gesture input."""

        speed = config.PORTAL_ANIM_SPEED
        if self._opening:
            self._anim_t = min(1.0, self._anim_t + speed / 30.0)
            if self._anim_t >= 1.0:
                self._opening = False
        elif self._closing:
            self._anim_t = max(0.0, self._anim_t - speed / 30.0)
            if self._anim_t <= 0.0:
                self._closing = False
                self.is_open = False
                self._anim_t = 0.0
                return

        if not self.is_open:
            return

        self._update_particles(t)

        # Reset hover
        self._hovered_idx = -1
        self._hovered_cat = -1

        if cursor_pos is None:
            return

        cx, cy = cursor_pos
        pw = config.PORTAL_WIDTH
        ph = config.PORTAL_HEIGHT
        px = (self.frame_w - pw) // 2
        py = (self.frame_h - ph) // 2

        # Outside portal → pinch to close
        if not (px <= cx <= px + pw and py <= cy <= py + ph):
            if is_pinch:
                self.close()
            return

        # Local coordinates
        lx = cx - px
        ly = cy - py

        # ── Category tabs (local y ≈ 50-80) ──
        if 50 <= ly <= 80:
            cat_w = 80
            cat_start = 20
            cats = ["All", "PDF", "Images"]
            for i in range(len(cats)):
                cx1 = cat_start + i * (cat_w + 10)
                if cx1 <= lx <= cx1 + cat_w:
                    self._hovered_cat = i
                    if is_pinch:
                        self._category = cats[i]
                    break

        # ── File items (local y ≈ 90 to ph-90) ──
        elif 90 <= ly <= ph - 90:
            items = self._filtered_items()
            item_h = config.PORTAL_ITEM_HEIGHT
            visible_y = ly - 90 + self._scroll_y
            idx = int(visible_y // item_h)
            if 0 <= idx < len(items):
                self._hovered_idx = idx
                if is_pinch:
                    self._result_path = items[idx].path
                    self.close()

        # ── Browse button (local y ≈ ph-80 to ph-40) ──
        elif ph - 80 <= ly <= ph - 40:
            btn_w = 200
            bx_start = (pw - btn_w) // 2
            if bx_start <= lx <= bx_start + btn_w:
                self._hovered_idx = -2
                if is_pinch:
                    self._trigger_browse()

    # ── Internal ────────────────────────────────────────────

    def _trigger_browse(self):
        """Open the OS file dialog. Blocking."""
        from document_manager import open_file_dialog
        path = open_file_dialog()
        if path:
            self.add_recent(path)
            self._result_path = path
            self.close()

    def _filtered_items(self) -> list[FileEntry]:
        if self._category == "All":
            return self.recent_files
        elif self._category == "PDF":
            return [f for f in self.recent_files if f.category == "PDF"]
        else:
            return [f for f in self.recent_files if f.category == "Image"]

    # ── Particles ───────────────────────────────────────────

    def _spawn_particles(self):
        self._particles = []
        for _ in range(30):
            self._particles.append({
                "angle": np.random.uniform(0, 2 * math.pi),
                "speed": np.random.uniform(0.5, 2.0),
                "radius": np.random.uniform(0.8, 1.2),
                "life": np.random.uniform(0.5, 2.0),
                "born": time.time(),
                "size": np.random.randint(1, 4),
            })

    def _update_particles(self, t: float):
        now = time.time()
        self._particles = [p for p in self._particles
                           if now - p["born"] < p["life"]]
        if (now - self._last_particle_t > 0.15
                and self.is_open and not self._closing):
            self._last_particle_t = now
            self._particles.append({
                "angle": np.random.uniform(0, 2 * math.pi),
                "speed": np.random.uniform(0.5, 1.5),
                "radius": np.random.uniform(0.9, 1.15),
                "life": np.random.uniform(0.8, 1.8),
                "born": now,
                "size": np.random.randint(1, 3),
            })

    # ── Render ──────────────────────────────────────────────

    def render(self, frame: np.ndarray, t: float):
        """Draw the portal on the frame."""
        if self._anim_t <= 0.01:
            return

        h, w = frame.shape[:2]
        pw = config.PORTAL_WIDTH
        ph = config.PORTAL_HEIGHT

        # Ease-out-back for satisfying overshoot
        ease = self._ease_out_back(self._anim_t)

        sw = int(pw * ease)
        sh = int(ph * ease)
        sx = (w - sw) // 2
        sy = (h - sh) // 2

        if sw < 20 or sh < 20:
            return

        # ─── Dim background ───
        dim = frame.copy()
        cv2.rectangle(dim, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(dim, 0.45, frame, 0.55, 0, frame)

        # ─── Outer glow rings ───
        glow_ov = frame.copy()
        for i in range(4):
            d = 18 - i * 4
            rounded_rect(glow_ov,
                         (sx - d, sy - d), (sx + sw + d, sy + sh + d),
                         config.PORTAL_GLOW_COLOR, 2, 18)
        a = config.PORTAL_GLOW_ALPHA * ease
        cv2.addWeighted(glow_ov, a, frame, 1 - a, 0, frame)

        # ─── Panel background ───
        ov = frame.copy()
        rounded_rect(ov, (sx, sy), (sx + sw, sy + sh),
                      config.PORTAL_BG, -1, 14)
        ba = config.PORTAL_BG_ALPHA * ease
        cv2.addWeighted(ov, ba, frame, 1 - ba, 0, frame)

        # ─── Pulsing border ───
        pulse = 0.7 + 0.3 * math.sin(t * 3.0)
        bc = tuple(int(c * pulse) for c in config.PORTAL_BORDER_COLOR)
        rounded_rect(frame, (sx, sy), (sx + sw, sy + sh), bc, 2, 14)

        # ─── Particles ───
        self._render_particles(frame, sx, sy, sw, sh, t)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Scale-factor for text placement (map portal-local → screen)
        def lx(local_x: int) -> int:
            return sx + int(local_x * sw / pw)

        def ly(local_y: int) -> int:
            return sy + int(local_y * sh / ph)

        # ─── Title bar ───
        self._draw_star(frame, lx(18), ly(28), int(8 * ease),
                        config.PORTAL_ACCENT)
        cv2.putText(frame, "VR FILE PORTAL", (lx(36), ly(33)),
                    font, 0.65 * ease, config.PORTAL_TITLE_COLOR,
                    2, cv2.LINE_AA)

        close_text = "[L] CLOSE"
        (cw, _), _ = cv2.getTextSize(close_text, font, 0.35, 1)
        cv2.putText(frame, close_text,
                    (sx + sw - cw - int(14 * ease), ly(30)),
                    font, 0.35, config.PORTAL_DIM_COLOR, 1, cv2.LINE_AA)

        # Separator
        cv2.line(frame, (lx(10), ly(45)), (sx + sw - lx(10) + sx, ly(45)),
                 (40, 40, 50), 1, cv2.LINE_AA)

        # ─── Category tabs ───
        cats = ["All", "PDF", "Images"]
        cat_w = int(80 * ease)
        cat_start_x = lx(20)
        cat_y = ly(55)

        for i, cat in enumerate(cats):
            cx1 = cat_start_x + i * (cat_w + int(10 * ease))
            is_active = (cat == self._category)
            is_hover = (self._hovered_cat == i)

            if is_active:
                rounded_rect(frame, (cx1, cat_y),
                              (cx1 + cat_w, cat_y + int(25 * ease)),
                              config.PORTAL_CATEGORY_ACTIVE, -1, 5)
                rounded_rect(frame, (cx1, cat_y),
                              (cx1 + cat_w, cat_y + int(25 * ease)),
                              config.PORTAL_ACCENT, 1, 5)
            elif is_hover:
                rounded_rect(frame, (cx1, cat_y),
                              (cx1 + cat_w, cat_y + int(25 * ease)),
                              config.PORTAL_ITEM_HOVER, -1, 5)

            tc = config.PORTAL_ACCENT if is_active else config.PORTAL_TEXT_COLOR
            cv2.putText(frame, cat,
                        (cx1 + int(10 * ease), cat_y + int(18 * ease)),
                        font, 0.40 * ease, tc, 1, cv2.LINE_AA)

        # ─── File items ───
        items = self._filtered_items()
        item_h = int(config.PORTAL_ITEM_HEIGHT * ease)
        list_top = ly(90)
        list_bot = sy + sh - int(90 * ease)
        max_visible = max(1, (list_bot - list_top) // max(1, item_h))

        if not items:
            # Empty state
            ey = (list_top + list_bot) // 2
            empty = "No recent files"
            (ew, _), _ = cv2.getTextSize(empty, font, 0.45, 1)
            cv2.putText(frame, empty, (sx + sw // 2 - ew // 2, ey),
                        font, 0.45, config.PORTAL_DIM_COLOR, 1, cv2.LINE_AA)
            hint = "Use Browse to load files"
            (hw, _), _ = cv2.getTextSize(hint, font, 0.35, 1)
            cv2.putText(frame, hint, (sx + sw // 2 - hw // 2, ey + 24),
                        font, 0.35, config.PORTAL_DIM_COLOR, 1, cv2.LINE_AA)
        else:
            for i, item in enumerate(items[:max_visible]):
                iy = list_top + i * item_h
                is_hover = (self._hovered_idx == i)

                if is_hover:
                    ov2 = frame.copy()
                    rounded_rect(ov2,
                                  (sx + int(10 * ease), iy),
                                  (sx + sw - int(10 * ease),
                                   iy + item_h - 4),
                                  config.PORTAL_ITEM_HOVER, -1, 6)
                    cv2.addWeighted(ov2, 0.6, frame, 0.4, 0, frame)

                # File type icon
                icon_cx = sx + int(30 * ease)
                icon_cy = iy + item_h // 2
                if item.category == "PDF":
                    self._draw_pdf_icon(frame, icon_cx, icon_cy,
                                        max(1, int(ease * 10)))
                else:
                    self._draw_image_icon(frame, icon_cx, icon_cy,
                                          max(1, int(ease * 10)))

                # File name
                nc = (config.PORTAL_ACCENT if is_hover
                      else config.PORTAL_TEXT_COLOR)
                cv2.putText(frame, item.name,
                            (sx + int(52 * ease), iy + int(20 * ease)),
                            font, 0.42 * ease, nc, 1, cv2.LINE_AA)

                # Truncated directory path
                dir_path = os.path.dirname(item.path)
                if len(dir_path) > 50:
                    dir_path = "..." + dir_path[-47:]
                cv2.putText(frame, dir_path,
                            (sx + int(52 * ease), iy + int(36 * ease)),
                            font, 0.30 * ease, config.PORTAL_DIM_COLOR,
                            1, cv2.LINE_AA)

                # Separator between items
                if i < len(items) - 1 and i < max_visible - 1:
                    cv2.line(frame,
                             (sx + int(50 * ease), iy + item_h - 4),
                             (sx + sw - int(20 * ease), iy + item_h - 4),
                             (35, 35, 45), 1, cv2.LINE_AA)

        # ─── Browse button ───
        btn_w = int(200 * ease)
        btn_h = int(36 * ease)
        btn_x = sx + (sw - btn_w) // 2
        btn_y = sy + sh - int(75 * ease)
        is_browse_hover = (self._hovered_idx == -2)

        btn_bg = (config.PORTAL_ITEM_HOVER if is_browse_hover
                  else (30, 30, 40))
        btn_border = (config.PORTAL_BROWSE_COLOR if is_browse_hover
                      else config.PORTAL_DIM_COLOR)

        rounded_rect(frame, (btn_x, btn_y),
                      (btn_x + btn_w, btn_y + btn_h),
                      btn_bg, -1, 8)
        rounded_rect(frame, (btn_x, btn_y),
                      (btn_x + btn_w, btn_y + btn_h),
                      btn_border, 1, 8)

        browse_text = "BROWSE FILES"
        (bw, bh), _ = cv2.getTextSize(browse_text, font, 0.42, 1)
        btc = (config.PORTAL_BROWSE_COLOR if is_browse_hover
               else config.PORTAL_TEXT_COLOR)
        bx_text = btn_x + btn_w // 2 - bw // 2
        by_text = btn_y + btn_h // 2 + bh // 2
        # Folder icon
        self._draw_folder_icon(frame, bx_text - int(20 * ease),
                               btn_y + btn_h // 2)
        cv2.putText(frame, browse_text, (bx_text, by_text),
                    font, 0.42, btc, 1, cv2.LINE_AA)

        # ─── Footer instructions ───
        inst = "Point to hover  |  Pinch to select"
        (iw, _), _ = cv2.getTextSize(inst, font, 0.32, 1)
        cv2.putText(frame, inst,
                    (sx + sw // 2 - iw // 2, sy + sh - int(18 * ease)),
                    font, 0.32, config.PORTAL_DIM_COLOR, 1, cv2.LINE_AA)

    # ── Drawing helpers ─────────────────────────────────────

    def _render_particles(self, frame, px, py, pw, ph, t):
        now = time.time()
        cx = px + pw // 2
        cy = py + ph // 2
        diag = math.sqrt(pw * pw + ph * ph) / 2

        for p in self._particles:
            age = now - p["born"]
            life_frac = age / p["life"]
            if life_frac > 1.0:
                continue

            angle = p["angle"] + age * p["speed"]
            r = diag * p["radius"]
            x = int(cx + r * math.cos(angle))
            y = int(cy + r * 0.6 * math.sin(angle))  # elliptical orbit

            alpha = (1.0 - life_frac) * 0.8
            size = p["size"]
            color = tuple(int(c * alpha) for c in config.PORTAL_ACCENT)
            cv2.circle(frame, (x, y), size, color, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_star(frame, cx, cy, r, color):
        if r < 2:
            return
        pts = []
        for i in range(10):
            angle = math.pi / 2 + i * math.pi / 5
            rd = r if i % 2 == 0 else r // 2
            pts.append([int(cx + rd * math.cos(angle)),
                        int(cy - rd * math.sin(angle))])
        cv2.fillPoly(frame, [np.array(pts, np.int32)], color, cv2.LINE_AA)

    @staticmethod
    def _draw_pdf_icon(frame, cx, cy, s=10):
        cv2.rectangle(frame, (cx - s + 2, cy - s), (cx + s - 2, cy + s),
                      config.PORTAL_ICON_PDF, 1, cv2.LINE_AA)
        cv2.line(frame, (cx + s - 6, cy - s), (cx + s - 2, cy - s + 4),
                 config.PORTAL_ICON_PDF, 1, cv2.LINE_AA)
        cv2.putText(frame, "P", (cx - 4, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    config.PORTAL_ICON_PDF, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_image_icon(frame, cx, cy, s=10):
        cv2.rectangle(frame, (cx - s + 2, cy - s), (cx + s - 2, cy + s),
                      config.PORTAL_ICON_IMAGE, 1, cv2.LINE_AA)
        pts = np.array([
            [cx - s + 4, cy + s - 2],
            [cx - 2, cy - 2],
            [cx + 2, cy + 2],
            [cx + s - 4, cy - 4],
            [cx + s - 2, cy + s - 2],
        ], np.int32)
        cv2.polylines(frame, [pts], False, config.PORTAL_ICON_IMAGE,
                       1, cv2.LINE_AA)
        cv2.circle(frame, (cx - 3, cy - 5), 3,
                   config.PORTAL_ICON_IMAGE, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_folder_icon(frame, cx, cy):
        s = 8
        cv2.rectangle(frame, (cx - s, cy - s // 2 + 2),
                      (cx + s, cy + s // 2 + 2),
                      config.PORTAL_BROWSE_COLOR, 1, cv2.LINE_AA)
        cv2.line(frame, (cx - s, cy - s // 2 + 2),
                 (cx - s // 2, cy - s + 1),
                 config.PORTAL_BROWSE_COLOR, 1, cv2.LINE_AA)
        cv2.line(frame, (cx - s // 2, cy - s + 1),
                 (cx + s // 4, cy - s + 1),
                 config.PORTAL_BROWSE_COLOR, 1, cv2.LINE_AA)
        cv2.line(frame, (cx + s // 4, cy - s + 1),
                 (cx + s // 2, cy - s // 2 + 2),
                 config.PORTAL_BROWSE_COLOR, 1, cv2.LINE_AA)

    @staticmethod
    def _ease_out_back(t: float) -> float:
        """Ease-out-back curve — satisfying spring overshoot."""
        c1 = 1.70158
        c3 = c1 + 1.0
        return 1.0 + c3 * pow(t - 1, 3) + c1 * pow(t - 1, 2)
