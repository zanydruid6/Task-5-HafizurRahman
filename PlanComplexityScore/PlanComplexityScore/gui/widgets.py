"""
widgets.py -- reusable visual widgets built on matplotlib, embedded into
customtkinter frames. Kept separate from app.py so they can be unit-tested
without spinning up the full window.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend swapped to TkAgg by app.py at import time when a display exists
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Wedge, Circle
import customtkinter as ctk

from . import theme

plt.rcParams.update(theme.MPL_RC)


class GaugeWidget(ctk.CTkFrame):
    """Semi-circular risk gauge, 0-100."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color=theme.BG_PANEL, **kwargs)
        self.fig, self.ax = plt.subplots(figsize=(4.2, 2.6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.set_value(0, "Low", theme.RISK_LOW)

    def set_value(self, value: float, label: str, color: str):
        self.ax.clear()
        self.ax.set_xlim(-1.25, 1.25)
        self.ax.set_ylim(-0.15, 1.25)
        self.ax.axis("off")

        # background track
        bands = [
            (0, 30, theme.RISK_LOW), (30, 55, theme.RISK_MODERATE),
            (55, 75, theme.RISK_HIGH), (75, 100, theme.RISK_VERY_HIGH),
        ]
        for lo, hi, col in bands:
            theta1 = 180 - (lo / 100) * 180
            theta2 = 180 - (hi / 100) * 180
            w = Wedge((0, 0), 1.0, theta2, theta1, width=0.22,
                      facecolor=col, edgecolor=theme.BG_PANEL, linewidth=2, alpha=0.35)
            self.ax.add_patch(w)

        # needle-less filled arc up to value
        theta_val = 180 - (value / 100) * 180
        w = Wedge((0, 0), 1.0, theta_val, 180, width=0.22,
                  facecolor=color, edgecolor=theme.BG_PANEL, linewidth=2)
        self.ax.add_patch(w)

        # center readout
        self.ax.text(0, 0.42, f"{value:.0f}", ha="center", va="center",
                     fontsize=34, fontweight="bold", color=theme.TEXT_PRIMARY,
                     family=theme.FONT_FAMILY)
        self.ax.text(0, 0.15, label.upper() + " COMPLEXITY", ha="center", va="center",
                     fontsize=10, color=color, fontweight="bold", family=theme.FONT_FAMILY)

        self.fig.patch.set_facecolor(theme.BG_PANEL)
        self.ax.set_facecolor(theme.BG_PANEL)
        self.canvas.draw()


class ContributionBarWidget(ctk.CTkFrame):
    """Horizontal bar chart of what's driving the score/prediction."""

    LABELS = {
        "mcs_inv": "Low Modulation Complexity (MCS)",
        "small_aperture": "Small Aperture Frequency",
        "leaf_travel": "Mean Leaf Travel",
        "edge_metric": "Aperture Jaggedness",
        "mu_per_cp": "Low MU per Control Point",
        "gantry_speed_var": "Gantry Speed Variability",
    }

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color=theme.BG_PANEL, **kwargs)
        self.fig, self.ax = plt.subplots(figsize=(5.2, 3.0), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def set_data(self, contributions: dict):
        self.ax.clear()
        items = sorted(contributions.items(), key=lambda kv: kv[1])
        labels = [self.LABELS.get(k, k) for k, _ in items]
        values = [v for _, v in items]
        colors = [theme.CYAN if v < max(values, default=1) * 0.8 else theme.GOLD for v in values]
        bars = self.ax.barh(labels, values, color=colors, height=0.55)
        self.ax.set_xlabel("Contribution to Complexity Score")
        for spine in ["top", "right"]:
            self.ax.spines[spine].set_visible(False)
        for b, v in zip(bars, values):
            self.ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}",
                        va="center", fontsize=9, color=theme.TEXT_SECONDARY)
        self.fig.tight_layout()
        self.canvas.draw()


class ApertureViewWidget(ctk.CTkFrame):
    """Draws the MLC aperture at a chosen control point for a chosen beam."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color=theme.BG_PANEL, **kwargs)
        self.fig, self.ax = plt.subplots(figsize=(4.0, 4.0), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw_aperture(self, leaf_positions: np.ndarray, boundaries: np.ndarray, title=""):
        self.ax.clear()
        if boundaries is None or len(boundaries) < 2 or leaf_positions is None:
            self.ax.text(0.5, 0.5, "No MLC data", ha="center", va="center",
                        color=theme.TEXT_MUTED, transform=self.ax.transAxes)
            self.canvas.draw()
            return
        n = min(len(boundaries) - 1, len(leaf_positions))
        for i in range(n):
            y0, y1 = boundaries[i], boundaries[i + 1]
            a, b = leaf_positions[i]
            # closed leaf regions (blocked)
            self.ax.add_patch(plt.Rectangle((-110, y0), 110 + a, y1 - y0,
                                            color=theme.STEEL_BLUE, alpha=0.5))
            self.ax.add_patch(plt.Rectangle((b, y0), 110 - b, y1 - y0,
                                            color=theme.STEEL_BLUE, alpha=0.5))
            # open field
            self.ax.add_patch(plt.Rectangle((a, y0), b - a, y1 - y0,
                                            color=theme.CYAN, alpha=0.55))
        self.ax.set_xlim(-110, 110)
        self.ax.set_ylim(boundaries.min(), boundaries.max())
        self.ax.set_aspect("equal")
        self.ax.set_title(title, fontsize=10, color=theme.TEXT_SECONDARY)
        self.ax.set_xlabel("mm")
        self.fig.tight_layout()
        self.canvas.draw()
