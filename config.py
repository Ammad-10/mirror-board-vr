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


DEFAULT_INTERACTION_MODE = InteractionMode.GESTURE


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
OEF_MIN_CUTOFF = 0.8        # lower = smoother, more lag
OEF_BETA       = 0.005      # higher = faster reaction to speed
OEF_D_CUTOFF   = 1.0


# ============================================================
# Velocity-Adaptive Smoothing  (Apple-style)
# ============================================================
# When hand moves slowly → max smoothing (OEF_MIN_CUTOFF_SLOW)
# When hand moves fast   → min smoothing (OEF_MIN_CUTOFF_FAST)
OEF_MIN_CUTOFF_SLOW = 0.4      # ultra-smooth for stationary/slow hand
OEF_MIN_CUTOFF_FAST = 3.0      # responsive during fast movement
OEF_BETA_SLOW       = 0.001    # minimal speed-reactivity when slow
OEF_BETA_FAST       = 0.05     # high speed-reactivity when fast
OEF_SPEED_SLOW      = 3.0      # px/frame below = "slow"
OEF_SPEED_FAST      = 40.0     # px/frame above = "fast"


# ============================================================
# Gesture Thresholds  (Apple VR-level precision)
# ============================================================
PINCH_THRESHOLD         = 35      # thumb-index < this → SELECT (tighter for faster response)
PLACE_THRESHOLD         = 42      # thumb-middle < this → PLACE (optimized for natural gesture)
DRAW_THUMB_INDEX_MIN    = 28      # marker-hold band low (tighter for precision)
DRAW_THUMB_INDEX_MAX    = 200     # marker-hold band high (reduced for better control)
GESTURE_DEBOUNCE_DRAW   = 1       # frames to confirm DRAW (instant for Apple VR feel)
GESTURE_DEBOUNCE_OTHER  = 2       # frames for other gestures (faster transitions)
TOOLBAR_SELECT_COOLDOWN = 12      # frames between toolbar selections (reduced for rapid interaction)

# ML Gesture Recognizer confidence floor (per-gesture fine-tuning in gesture_engine.py)
ML_GESTURE_MIN_CONFIDENCE = 0.50


# ============================================================
# Pinch State Machine  (Apple Vision Pro style)
# ============================================================
# Pinch detection uses 3D-aware distance + angle between thumb & index
# Optimized for Apple VR-level responsiveness and natural feel
PINCH_ENTER_DISTANCE     = 32.0    # px: thumb-index < this → pinch starts (tighter for faster response)
PINCH_EXIT_DISTANCE      = 50.0    # px: thumb-index > this → pinch ends (hysteresis - reduced for snappier feel)
PINCH_3D_WEIGHT          = 0.35    # blend weight for z-axis in pinch distance (increased for better depth awareness)

# Tap detection: quick pinch + release (Apple VR-style instant response)
TAP_MAX_FRAMES           = 10      # max frames pinch held to count as tap (faster for instant feel)
TAP_COOLDOWN_FRAMES      = 6       # frames to wait before next tap registers (reduced for rapid interactions)
TAP_MAX_MOVEMENT         = 20.0    # max px movement during tap (tighter for more precise taps)

# Pinch-and-drag: sustained pinch (optimized for natural drawing)
PINCH_HOLD_MIN_FRAMES    = 3       # frames of sustained pinch before drag starts (faster start for low latency)
PINCH_DRAG_DEAD_ZONE     = 3.0     # px movement threshold to begin dragging (reduced for immediate response)

# Hand stability (Apple VR-level jitter rejection)
STABILITY_WINDOW         = 6       # frames to measure hand jitter (faster response)
STABILITY_JITTER_LOW     = 1.5     # px: below = very stable (tighter threshold)
STABILITY_JITTER_HIGH    = 12.0    # px: above = unstable (reduced for better filtering)
STABILITY_GATE_THRESHOLD = 18.0    # px jitter: above this, ignore gesture changes (tighter for precision)

# Palm rejection
PALM_REJECT_ENABLED      = True    # ignore gestures when palm faces away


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
# Toolbar  (VR glass theme - Apple VR enhanced)
# ============================================================
TOOLBAR_HEIGHT        = 72          # slightly taller for better touch targets
TOOLBAR_MARGIN        = 10          # increased margin for cleaner look
TOOLBAR_CORNER_RADIUS = 18          # larger radius for modern feel
TOOLBAR_BG            = (18, 18, 24)  # darker for better contrast
TOOLBAR_BG_ALPHA      = 0.88        # more opaque for clarity
TOOLBAR_HOVER         = (55, 55, 65)  # brighter hover for better feedback
TOOLBAR_ACTIVE_BG     = (60, 50, 38)   # enhanced active state
TOOLBAR_ACCENT        = (255, 195, 60)  # brighter accent
TOOLBAR_TEXT           = (220, 220, 230)  # brighter text
TOOLBAR_TEXT_DIM       = (130, 130, 140)  # improved dim text
TOOLBAR_SEPARATOR      = (60, 60, 70)     # better visibility
TOOLBAR_ICON           = (200, 200, 210)  # brighter icons
TOOLBAR_ICON_ACTIVE    = (255, 210, 90)   # enhanced active icon

MODE_MANUAL_COLOR  = (80, 200, 120)
MODE_GESTURE_COLOR = (255, 140, 60)


# ============================================================
# Cursor & Effects
# ============================================================
CURSOR_DRAW   = (255, 210, 90)   # brighter for better visibility
CURSOR_IDLE   = (180, 180, 195)  # improved contrast
CURSOR_ERASE  = (120, 120, 255)  # more vibrant
CURSOR_SELECT = (100, 230, 255)  # brighter cyan
CURSOR_PLACE  = (140, 255, 220)  # enhanced green
CURSOR_LASER  = (100, 100, 255)  # brighter red
TRAIL_LENGTH  = 15               # longer trail for smoother feel

# Presence ring — VR-style glow circle around the active point (Apple VR enhanced)
PRESENCE_RING_RADIUS  = 32          # slightly larger for better visibility
PRESENCE_RING_ALPHA   = 0.28        # increased opacity for clearer feedback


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
# Gesture Hysteresis  (prevents flickering - Apple VR optimized)
# ============================================================
GESTURE_HYSTERESIS_FRAMES = 1    # extra frames needed to LEAVE confirmed action (reduced for snappier feel)


# ============================================================
# Stroke Tapering  (natural pen start/end)
# ============================================================
TAPER_ENABLED    = True
TAPER_LENGTH     = 6        # number of points to taper at start/end
TAPER_MIN_FACTOR = 0.15     # minimum thickness factor at taper tip


# ============================================================
# Presence Ring Animation  (Apple VR-style smooth pulsing)
# ============================================================
PRESENCE_PULSE_SPEED  = 4.0     # Hz (slightly faster for more responsive feel)
PRESENCE_PULSE_AMOUNT = 0.20    # radius variation ±% (reduced for subtlety)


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
VELOCITY_SMOOTHING      = 0.35      # EMA alpha for hand velocity
SWIPE_SPEED_THRESHOLD   = 180.0     # px/frame to trigger swipe
PINCH_OPEN_DISTANCE     = 120.0     # distance where pinch_strength = 0

# Per-finger curl thresholds (0=straight, 1=curled) - Apple VR precision
CURL_EXTENDED_BELOW     = 0.30      # finger is "extended" if curl < this (tighter for better detection)
CURL_CURLED_ABOVE       = 0.65      # finger is "curled" if curl > this (adjusted for natural hand positions)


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
