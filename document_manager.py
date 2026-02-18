"""
Mirror Board VR — Document Manager
=====================================
Load, place, and manipulate PDF pages and images on the canvas.

  * PDF support via PyMuPDF (optional — falls back to image-only)
  * Place / move / resize documents with the PLACE gesture
  * Page navigation for multi-page PDFs
  * Shadow, border, title bar rendering
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

import config

try:
    import fitz                      # PyMuPDF
    HAS_PDF = True
except ImportError:
    HAS_PDF = False


# ============================================================
# Document Card
# ============================================================

@dataclass
class DocCard:
    """A document or image placed on the canvas."""
    image:    np.ndarray
    x:        int
    y:        int
    scale:    float        = 1.0
    title:    str          = ""
    page:     int          = 0
    total_pages: int       = 1
    _source:  str          = ""
    _pages:   list         = field(default_factory=list, repr=False)

    @property
    def w(self) -> int:
        return int(self.image.shape[1] * self.scale)

    @property
    def h(self) -> int:
        return int(self.image.shape[0] * self.scale)

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def scaled_image(self) -> np.ndarray:
        if abs(self.scale - 1.0) < 0.01:
            return self.image
        return cv2.resize(self.image, (self.w, self.h),
                          interpolation=cv2.INTER_AREA)


# ============================================================
# Document Manager
# ============================================================

class DocumentManager:
    """Manages all document cards on the canvas."""

    def __init__(self):
        self.cards: list[DocCard] = []
        self._grabbed: DocCard | None = None
        self._grab_offset: tuple[int, int] = (0, 0)

    # ── Loading ──────────────────────────────────────────────

    def load_file(self, path: str, x: int = 100, y: int = 100) -> DocCard | None:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            return self._load_pdf(path, x, y)
        if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"):
            return self._load_image(path, x, y)
        return None

    def _load_image(self, path: str, x: int, y: int) -> DocCard | None:
        img = cv2.imread(path)
        if img is None:
            return None
        img = self._fit(img)
        card = DocCard(image=img, x=x, y=y,
                       title=os.path.basename(path), _source=path)
        self.cards.append(card)
        return card

    def _load_pdf(self, path: str, x: int, y: int) -> DocCard | None:
        if not HAS_PDF:
            print("[DocManager] PyMuPDF not installed — PDF support disabled.")
            return None
        try:
            doc = fitz.open(path)
        except Exception as e:
            print(f"[DocManager] Cannot open PDF: {e}")
            return None

        pages: list[np.ndarray] = []
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            arr = arr.reshape(pix.h, pix.w, pix.n)
            if pix.n == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            pages.append(self._fit(arr))
        doc.close()

        if not pages:
            return None
        card = DocCard(
            image=pages[0], x=x, y=y,
            title=os.path.basename(path),
            total_pages=len(pages),
            _source=path, _pages=pages,
        )
        self.cards.append(card)
        return card

    @staticmethod
    def _fit(img: np.ndarray) -> np.ndarray:
        """Scale image so largest dimension ≤ DOC_MAX_RENDER_DIM."""
        h, w = img.shape[:2]
        mx = config.DOC_MAX_RENDER_DIM
        if max(h, w) <= mx:
            return img
        s = mx / max(h, w)
        return cv2.resize(img, (int(w * s), int(h * s)),
                          interpolation=cv2.INTER_AREA)

    # ── Grab / move ──────────────────────────────────────────

    def card_at(self, x: int, y: int) -> DocCard | None:
        for card in reversed(self.cards):
            if card.contains(x, y):
                return card
        return None

    def grab(self, x: int, y: int) -> bool:
        card = self.card_at(x, y)
        if card is None:
            return False
        self._grabbed = card
        self._grab_offset = (x - card.x, y - card.y)
        # Bring to front
        self.cards.remove(card)
        self.cards.append(card)
        return True

    def move_grabbed(self, x: int, y: int) -> None:
        if self._grabbed:
            self._grabbed.x = x - self._grab_offset[0]
            self._grabbed.y = y - self._grab_offset[1]

    def release(self) -> None:
        self._grabbed = None

    @property
    def is_grabbing(self) -> bool:
        return self._grabbed is not None

    # ── Page navigation ──────────────────────────────────────

    def next_page(self, card: DocCard) -> None:
        if card._pages and card.page < card.total_pages - 1:
            card.page += 1
            card.image = card._pages[card.page]

    def prev_page(self, card: DocCard) -> None:
        if card._pages and card.page > 0:
            card.page -= 1
            card.image = card._pages[card.page]

    def remove(self, card: DocCard) -> None:
        if card in self.cards:
            self.cards.remove(card)
            if self._grabbed is card:
                self._grabbed = None

    def remove_top(self) -> bool:
        """Remove the topmost (last) card. Returns True if removed."""
        if not self.cards:
            return False
        card = self.cards.pop()
        if self._grabbed is card:
            self._grabbed = None
        return True

    def scale_card(self, card: DocCard, delta: float) -> None:
        """Adjust a card's scale by *delta* (e.g. +0.1 to grow)."""
        card.scale = max(0.3, min(3.0, card.scale + delta))

    def scale_top(self, delta: float) -> None:
        """Scale the topmost card."""
        if self.cards:
            self.scale_card(self.cards[-1], delta)

    # ── Rendering ────────────────────────────────────────────

    def render(self, canvas: np.ndarray) -> None:
        """Render all document cards onto *canvas* (mutates in-place)."""
        ch, cw = canvas.shape[:2]

        for card in self.cards:
            img = card.scaled_image()
            ih, iw = img.shape[:2]
            x, y = card.x, card.y

            # Clipping
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(cw, x + iw), min(ch, y + ih)
            if x1 >= x2 or y1 >= y2:
                continue
            sx1, sy1 = x1 - x, y1 - y
            sx2, sy2 = x2 - x, y2 - y

            # Drop shadow
            so = config.DOC_SHADOW_OFFSET
            sx_a = max(0, x + so[0])
            sy_a = max(0, y + so[1])
            sx_b = min(cw, x + iw + so[0])
            sy_b = min(ch, y + ih + so[1])
            if sx_a < sx_b and sy_a < sy_b:
                ov = canvas[sy_a:sy_b, sx_a:sx_b].copy()
                dark = np.zeros_like(ov)
                a = config.DOC_SHADOW_ALPHA
                canvas[sy_a:sy_b, sx_a:sx_b] = (
                    ov.astype(np.float32) * (1 - a) +
                    dark.astype(np.float32) * a
                ).astype(np.uint8)

            # Image content
            canvas[y1:y2, x1:x2] = img[sy1:sy2, sx1:sx2]

            # Border
            grabbed = card is self._grabbed
            bc = config.DOC_BORDER_GRABBED if grabbed else config.DOC_BORDER_COLOR
            bt = 2 if grabbed else 1
            cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), bc, bt)

            # Title bar
            if card.title:
                th = config.DOC_TITLE_HEIGHT
                ty2 = min(ch, y1 + th)
                cv2.rectangle(canvas, (x1, y1), (x2 - 1, ty2),
                              config.DOC_TITLE_BG, -1)
                label = card.title
                if card.total_pages > 1:
                    label += f"  [{card.page + 1}/{card.total_pages}]"
                cv2.putText(canvas, label, (x1 + 6, y1 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            config.DOC_TITLE_TEXT, 1, cv2.LINE_AA)


def open_file_dialog() -> str | None:
    """Open a native file dialog. Returns path or None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Open Document",
            filetypes=[
                ("All supported", "*.pdf;*.png;*.jpg;*.jpeg;*.bmp;*.webp"),
                ("PDF files", "*.pdf"),
                ("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"),
            ],
        )
        root.destroy()
        return path if path else None
    except Exception:
        return None
