<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/MediaPipe-Gesture%20Recognizer-green?logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/OpenCV-4.8%2B-red?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

# ✋ Mirror Board VR

A **premium gesture-controlled virtual whiteboard** that turns your webcam into a VR-style drawing surface. Draw, erase, annotate, and present — all with natural hand gestures detected by a machine-learning model.

<p align="center">
  <em>No stylus. No touchscreen. Just your hand.</em>
</p>

---

## ✨ Features

### 🎨 Drawing Engine
- **Catmull-Rom spline** smoothing for silky curves
- **Velocity-based pressure** simulation — write slow for thick, fast for thin
- **Stroke tapering** — natural pen-on-paper start/end
- **Variable-width rendering** with per-point thickness
- **Tools:** Pen · Eraser · Highlighter · Laser pointer
- **10-colour palette** and **5 brush sizes**
- Unlimited **undo / redo**

### 🤖 ML Gesture Recognition
- **MediaPipe Gesture Recognizer** — whole-hand ML model (not just finger rules)
- Recognises: `Closed_Fist` · `Open_Palm` · `Pointing_Up` · `Victory` · `Thumb_Up` · `Thumb_Down` · `ILoveYou`
- **Hybrid system:** ML classification + fine-grained landmark distances
- **Gesture hysteresis** — prevents flickering between states
- **Confidence smoothing** — temporal averaging for stable readouts
- **Finger curl values** — continuous 0.0–1.0 per finger
- **Pinch strength** — continuous proximity measure
- **Swipe detection** — left/right for undo/redo
- **Palm direction & Z-depth** tracking

### 🖐️ Gesture Controls
| Gesture | Action |
|---|---|
| Thumb + Index touch | ✏️ **Draw / Write** |
| Open Palm | 🧽 **Erase** |
| Point finger | 👆 **Cursor / Hover** |
| Peace sign (V) | 🔴 **Laser pointer** |
| Pinch (all fingers down) | 🎯 **Select / Toolbar** |
| Thumb + Middle touch | 📄 **Place / Move document** |
| Closed Fist | ⏸️ **Idle / Pause** |
| Swipe Left / Right | ↩️ **Undo / Redo** |

### 📂 VR File Portal
- Immersive **animated file browser** — not just an OS dialog
- **Spring animation** with ease-out-back overshoot
- **Particle effects** orbiting the portal border
- **Pulsing glow** border with glass-morphism design
- **Category filters:** All · PDF · Images
- **Recent files** with type icons and path display
- **Gesture navigation** — point to hover, pinch to select
- Falls back to OS browse dialog for new files

### 📄 Documents
- Load **PDFs** (via PyMuPDF) and **images** (PNG, JPG, BMP, WebP)
- **Drag & move** documents with the Place gesture
- **Scale** documents with `+` / `-` keys
- **Page navigation** for multi-page PDFs
- Shadow, border, and title bar rendering

### 🎙️ Display Modes
- **Mirror mode** — see yourself with drawings overlaid on the camera feed
- **Whiteboard mode** — clean white canvas with subtle dot grid

### 🖥️ Interface
- **Glass-morphism VR toolbar** — hover to preview, pinch to select
- **Animated presence ring** — pulsing glow around your hand
- **Gesture confidence bar** — real-time ML model readout
- **Text annotations** — type and place labels on the canvas
- **Help overlay** — full gesture & keyboard guide (press `?`)
- **Startup banner** with hints
- **Debug overlay** — finger curls, speeds, depths, confidence

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Tab` | Toggle Manual / Gesture mode |
| `M` | Toggle Mirror / Whiteboard |
| `L` / `O` | Open VR File Portal |
| `T` | Add text annotation |
| `S` | Save canvas as PNG |
| `C` | Clear all strokes |
| `H` | Toggle hand skeleton |
| `D` | Toggle debug overlay |
| `?` / `F1` | Toggle help panel |
| `Delete` | Remove top document |
| `+` / `-` | Scale top document |
| `[` / `]` | Navigate PDF pages |
| `Ctrl+Z` | Undo |
| `Ctrl+Y` | Redo |
| `Q` / `Esc` | Quit |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- A **webcam** (720p or higher recommended)
- **Windows / macOS / Linux**

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/mirror-board-vr.git
cd mirror-board-vr

# Create virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download the ML Model

The MediaPipe Gesture Recognizer model is included in `assets/gesture_recognizer.task` (~8 MB).

If missing, download it from the [MediaPipe Model Zoo](https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer#models):

```bash
mkdir -p assets
curl -L -o assets/gesture_recognizer.task \
  https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task
```

### Run

```bash
python Mirror_Board.py
```

---

## 📁 Project Structure

```
mirror-board-vr/
├── Mirror_Board.py          # Main application & render loop
├── config.py                # All tunable constants & thresholds
├── hand_tracker.py          # MediaPipe Gesture Recognizer wrapper
├── gesture_engine.py        # ML-first hybrid gesture classifier
├── canvas_engine.py         # Spline smoothing, pressure, rendering
├── document_manager.py      # PDF/image loading & manipulation
├── ui_overlay.py            # Glass-morphism toolbar & UI
├── vr_file_portal.py        # VR-style animated file browser
├── requirements.txt         # Python dependencies
├── assets/
│   └── gesture_recognizer.task   # ML model (~8 MB)
├── saves/                   # Auto-created for PNG exports
└── README.md
```

---

## ⚙️ Configuration

All thresholds, colours, sizes, and behaviour are in [`config.py`](config.py). Key settings:

| Setting | Default | Description |
|---|---|---|
| `CAMERA_INDEX` | `0` | Webcam device index |
| `FRAME_WIDTH` | `1280` | Capture resolution width |
| `FRAME_HEIGHT` | `720` | Capture resolution height |
| `PINCH_THRESHOLD` | `38` | Pixel distance for pinch detection |
| `GESTURE_DEBOUNCE_DRAW` | `2` | Frames to confirm draw gesture |
| `GESTURE_HYSTERESIS_FRAMES` | `2` | Extra frames to leave a gesture |
| `PRESSURE_ENABLED` | `True` | Velocity-based thickness |
| `TAPER_ENABLED` | `True` | Stroke start/end tapering |
| `GRID_ENABLED` | `True` | Dot grid in whiteboard mode |

---

## 🏗️ Architecture

```
Camera Frame
    │
    ▼
MediaPipe Gesture Recognizer ──► ML gesture label + confidence
    │
    ▼
21 Hand Landmarks (raw)
    │
    ├──► One Euro Filter ──► Smooth pixel coords (drawing)
    │
    ├──► Finger curl / pinch / velocity / z-depth
    │
    └──► Gesture Engine (ML + distance hybrid)
              │
              ▼
         Debounced Action ──► Canvas / UI / Portal
```

---

## 🤝 Contributing

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [MediaPipe](https://mediapipe.dev/) — Hand tracking & gesture recognition
- [OpenCV](https://opencv.org/) — Computer vision & rendering
- [PyMuPDF](https://pymupdf.readthedocs.io/) — PDF support
- [One Euro Filter](http://cristal.univ-lille.fr/~casiez/1euro/) — Jitter-free smoothing

---

<p align="center">
  <strong>Mirror Board VR</strong> — Your hand is the controller.
</p>
