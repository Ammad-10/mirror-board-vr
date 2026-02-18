"""
Mirror Board VR — Configuration & Constants
=============================================
Premium gesture-controlled virtual whiteboard with VR-style interaction.
Every tunable value lives here.  Modify thresholds to taste.
"""

from enum import Enum, auto


# ============================================================
# Interaction Modes
# ============================================================

class InteractionMode(Enum):
    """
    MANUAL  – Pick tools via toolbar pinch, use selected tool with marker hold.
    GESTURE – Hand poses auto-switch draw / erase / place / laser.
    """
    MANUAL  = auto()
    GESTURE = auto()


DEFAULT_INTERACTION_MODE = InteractionMode.MANUAL


# ============================================================
# Camera
# ============================================================
CAMERA_INDEX  = 0
FRAME_WIDTH   = 1280
FRAME_HEIGHT  = 720
FPS           = 30


# ============================================================
# MediaPipe
# ============================================================
MAX_NUM_HANDS            = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE  = 0.7


# ============================================================
# One Euro Filter (cursor smoothing — filtered for draw point)
# ============================================================
OEF_MIN_CUTOFF = 1.0        # lower = smoother, more lag
OEF_BETA       = 0.01       # higher = faster reaction to speed
OEF_D_CUTOFF   = 1.0


# ============================================================
# Gesture Thresholds
# ============================================================
PINCH_THRESHOLD         = 38      # thumb-index < this → SELECT
PLACE_THRESHOLD         = 45      # thumb-middle < this → PLACE
DRAW_THUMB_INDEX_MIN    = 30      # marker-hold band low
DRAW_THUMB_INDEX_MAX    = 220     # marker-hold band high
GESTURE_DEBOUNCE_DRAW   = 2       # frames to confirm DRAW
GESTURE_DEBOUNCE_OTHER  = 3       # frames for other gestures
TOOLBAR_SELECT_COOLDOWN = 18      # frames between toolbar selections

# ML Gesture Recognizer confidence floor (per-gesture fine-tuning in gesture_engine.py)
ML_GESTURE_MIN_CONFIDENCE = 0.50


# ============================================================
# Drawing
# ============================================================
DEFAULT_COLOR     = (255, 255, 255)   # BGR white
DEFAULT_THICKNESS = 4
ERASER_RADIUS     = 40
HIGHLIGHTER_ALPHA = 0.35
MIN_DRAW_DISTANCE = 2                 # dead-zone px


# Colour palette (BGR)
COLORS = {
    "White":   (255, 255, 255),
    "Red":     (60,  60,  230),
    "Orange":  (50,  130, 255),
    "Yellow":  (70,  225, 250),
    "Green":   (110, 200, 70),
    "Cyan":    (220, 220, 50),
    "Blue":    (230, 130, 50),
    "Purple":  (190, 70,  170),
    "Pink":    (165, 115, 255),
    "Black":   (25,  25,  25),
}

BRUSH_SIZES = {
    "XS":  2,
    "S":   4,
    "M":   8,
    "L":  16,
    "XL": 26,
}


# ============================================================
# Stroke Smoothing  (Catmull-Rom spline)
# ============================================================
STROKE_SMOOTHING  = True
SPLINE_RESOLUTION = 4      # interpolated points per raw segment


# ============================================================
# Pressure Simulation  (velocity → thickness)
# ============================================================
PRESSURE_ENABLED    = True
PRESSURE_MIN_FACTOR = 0.30     # thickness multiplier at MAX speed
PRESSURE_MAX_FACTOR = 2.50     # thickness multiplier at MIN speed
PRESSURE_SPEED_MIN  = 3.0      # px/frame — below = max pressure
PRESSURE_SPEED_MAX  = 120.0    # px/frame — above = min pressure
PRESSURE_SMOOTHING  = 0.35     # EMA alpha for smooth transitions


# ============================================================
# Laser Pointer
# ============================================================
LASER_COLOR        = (60, 60, 255)      # BGR red-ish
LASER_GLOW_COLOR   = (100, 100, 255)
LASER_DOT_RADIUS   = 5
LASER_GLOW_RADIUS  = 28
LASER_TRAIL_LENGTH = 15


# ============================================================
# Document Cards
# ============================================================
DOC_MAX_RENDER_DIM = 500
DOC_BORDER_COLOR   = (200, 200, 210)
DOC_BORDER_GRABBED = (255, 180, 50)
DOC_SHADOW_OFFSET  = (6, 6)
DOC_SHADOW_ALPHA   = 0.35
DOC_TITLE_HEIGHT   = 24
DOC_TITLE_BG       = (30, 30, 38)
DOC_TITLE_TEXT     = (200, 200, 215)


# ============================================================
# Toolbar  (VR glass theme)
# ============================================================
TOOLBAR_HEIGHT        = 68
TOOLBAR_MARGIN        = 8
TOOLBAR_CORNER_RADIUS = 16
TOOLBAR_BG            = (22, 22, 28)
TOOLBAR_BG_ALPHA      = 0.82
TOOLBAR_HOVER         = (48, 48, 58)
TOOLBAR_ACTIVE_BG     = (50, 42, 32)
TOOLBAR_ACCENT        = (255, 180, 50)
TOOLBAR_TEXT           = (200, 200, 210)
TOOLBAR_TEXT_DIM       = (115, 115, 125)
TOOLBAR_SEPARATOR      = (55, 55, 65)
TOOLBAR_ICON           = (190, 190, 200)
TOOLBAR_ICON_ACTIVE    = (255, 200, 80)

MODE_MANUAL_COLOR  = (80, 200, 120)
MODE_GESTURE_COLOR = (255, 140, 60)


# ============================================================
# Cursor & Effects
# ============================================================
CURSOR_DRAW   = (255, 200, 80)
CURSOR_IDLE   = (170, 170, 180)
CURSOR_ERASE  = (100, 100, 255)
CURSOR_SELECT = (80, 220, 255)
CURSOR_PLACE  = (120, 255, 200)
CURSOR_LASER  = (80, 80, 255)
TRAIL_LENGTH  = 12

# Presence ring — VR-style glow circle around the active point
PRESENCE_RING_RADIUS  = 28
PRESENCE_RING_ALPHA   = 0.22


# ============================================================
# Status Bar
# ============================================================
STATUS_HEIGHT = 34
STATUS_BG     = (16, 16, 20)
STATUS_ALPHA  = 0.72


# ============================================================
# Display
# ============================================================
WINDOW_NAME   = "Mirror Board VR"
WHITEBOARD_BG = (245, 245, 248)
MIRROR_MODE   = True
SHOW_FPS      = True
SHOW_HAND     = False


# ============================================================
# Grid  (Whiteboard mode — subtle dot grid)
# ============================================================
GRID_ENABLED    = True
GRID_SPACING    = 40
GRID_COLOR      = (225, 225, 230)       # barely-visible dots
GRID_DOT_RADIUS = 1


# ============================================================
# Gesture Hysteresis  (prevents flickering)
# ============================================================
GESTURE_HYSTERESIS_FRAMES = 2    # extra frames needed to LEAVE confirmed action


# ============================================================
# Stroke Tapering  (natural pen start/end)
# ============================================================
TAPER_ENABLED    = True
TAPER_LENGTH     = 6        # number of points to taper at start/end
TAPER_MIN_FACTOR = 0.15     # minimum thickness factor at taper tip


# ============================================================
# Presence Ring Animation
# ============================================================
PRESENCE_PULSE_SPEED  = 3.5     # Hz
PRESENCE_PULSE_AMOUNT = 0.25    # radius variation ±%


# ============================================================
# Help Overlay
# ============================================================
HELP_BG_ALPHA      = 0.88
HELP_TITLE_COLOR   = (255, 200, 80)
HELP_TEXT_COLOR     = (200, 200, 215)
HELP_KEY_COLOR      = (120, 220, 255)
HELP_SECTION_COLOR  = (180, 140, 255)
HELP_DIM_COLOR      = (110, 110, 130)


# ============================================================
# Text Annotations
# ============================================================
TEXT_DEFAULT_FONT_SCALE = 0.7
TEXT_DEFAULT_COLOR      = (255, 255, 255)
TEXT_DEFAULT_THICKNESS  = 2
TEXT_BG_PADDING         = 8
TEXT_BG_COLOR           = (30, 30, 38)
TEXT_BG_ALPHA           = 0.6


# ============================================================
# Hand Model Upgrades
# ============================================================
VELOCITY_SMOOTHING      = 0.4       # EMA alpha for hand velocity
SWIPE_SPEED_THRESHOLD   = 180.0     # px/frame to trigger swipe
PINCH_OPEN_DISTANCE     = 120.0     # distance where pinch_strength = 0


# ============================================================
# VR File Portal
# ============================================================
PORTAL_WIDTH            = 620
PORTAL_HEIGHT           = 480
PORTAL_BG               = (16, 16, 22)
PORTAL_BG_ALPHA         = 0.93
PORTAL_BORDER_COLOR     = (255, 180, 50)
PORTAL_GLOW_COLOR       = (255, 200, 100)
PORTAL_GLOW_ALPHA       = 0.15
PORTAL_ITEM_HEIGHT      = 48
PORTAL_ITEM_HOVER       = (42, 42, 55)
PORTAL_ANIM_SPEED       = 4.0       # open/close animation speed
PORTAL_RECENT_MAX       = 10
PORTAL_ACCENT           = (255, 180, 50)
PORTAL_CATEGORY_ACTIVE  = (60, 42, 30)
PORTAL_TITLE_COLOR      = (255, 200, 80)
PORTAL_TEXT_COLOR        = (200, 200, 215)
PORTAL_DIM_COLOR         = (110, 110, 130)
PORTAL_ICON_PDF          = (60, 60, 230)
PORTAL_ICON_IMAGE        = (60, 200, 120)
PORTAL_BROWSE_COLOR      = (80, 220, 255)
