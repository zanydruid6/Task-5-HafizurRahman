"""
theme.py -- modern "Sunlight" light theme: white surfaces, warm off-white
voids, and a confident golden-yellow accent. Risk colors (green/amber/
orange/red) are kept deliberately distinct in hue from the accent yellow
so a "Moderate" risk badge is never visually confused with ordinary UI
chrome.
"""
import tkinter as tk
import tkinter.font as tkfont


def _first_available_font(candidates, default):
    """Pick the first installed font from a preference list; falls back safely."""
    existing_root = tk._get_default_root()
    temp_root = None
    try:
        root = existing_root
        if root is None:
            temp_root = tk.Tk()
            temp_root.withdraw()  # never show this probe window
            root = temp_root
        available = set(tkfont.families())
        for name in candidates:
            if name in available:
                return name
    except Exception:
        pass
    finally:
        if temp_root is not None:
            temp_root.destroy()
    return default


# Prefer platform-native fonts (Windows/Mac), gracefully fall back to common
# Linux fonts so the app still looks intentional in headless/dev environments.
FONT_FAMILY = _first_available_font(
    ["Segoe UI", "SF Pro Display", "Helvetica Neue", "Inter", "DejaVu Sans", "Liberation Sans"],
    "TkDefaultFont",
)
FONT_FAMILY_MONO = _first_available_font(
    ["Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono", "Liberation Mono"],
    "TkFixedFont",
)

# ---------------------------------------------------------------- surfaces
BG_VOID = "#FAF9F4"           # outermost app background, warm off-white
BG_PANEL = "#FFFFFF"          # card / panel background, crisp white
BG_PANEL_RAISED = "#FFFBEA"   # sidebar / header surface, soft yellow tint
BG_INPUT = "#FFF3C4"          # input / hover / active-nav fill, pale yellow

# ---------------------------------------------------------------- structure
BORDER = "#EEE8D5"
BORDER_SOFT = "#F4EFDE"

# ---------------------------------------------------------------- text
TEXT_PRIMARY = "#20241F"      # near-black warm charcoal
TEXT_SECONDARY = "#63675C"
TEXT_MUTED = "#9B9A8C"
TEXT_ON_ACCENT = "#20241F"    # dark text placed on top of the yellow accent

# ---------------------------------------------------------------- accents
CYAN = "#FFC72C"              # primary accent -- confident golden yellow
CYAN_DIM = "#E0A400"          # darker gold, for hover/pressed & small text
GOLD = "#C97A0A"              # secondary accent -- deeper amber, used to
                               # emphasize the single top driver in charts
STEEL_BLUE = "#D8D6C9"        # neutral warm gray -- "blocked" MLC regions

# ---------------------------------------------------------------- clinical risk semantics
RISK_LOW = "#1FA24A"
RISK_MODERATE = "#E08E00"
RISK_HIGH = "#E4600C"
RISK_VERY_HIGH = "#D6293E"

FONT_H1 = (FONT_FAMILY, 26, "bold")
FONT_H2 = (FONT_FAMILY, 17, "bold")
FONT_H3 = (FONT_FAMILY, 14, "bold")
FONT_BODY = (FONT_FAMILY, 13)
FONT_BODY_BOLD = (FONT_FAMILY, 13, "bold")
FONT_SMALL = (FONT_FAMILY, 11)
FONT_MONO = (FONT_FAMILY_MONO, 12)
FONT_SCORE = (FONT_FAMILY, 52, "bold")

MPL_RC = {
    "figure.facecolor": BG_PANEL,
    "axes.facecolor": BG_PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT_SECONDARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "text.color": TEXT_PRIMARY,
    "grid.color": BORDER_SOFT,
    "savefig.facecolor": BG_PANEL,
}


def risk_color(label: str) -> str:
    return {
        "Low": RISK_LOW,
        "Moderate": RISK_MODERATE,
        "High": RISK_HIGH,
        "Very High": RISK_VERY_HIGH,
    }.get(label, TEXT_SECONDARY)
