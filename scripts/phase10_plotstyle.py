"""Shared matplotlib styling for Phase 10 figures (static PNGs for the report)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Claim classes get fixed identities everywhere: Hedged / Neutral / Strong
CLAIM_COLORS = {"Hedged": "#257de0", "Neutral": "#b8b8b8", "Strong": "#f47230"}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SEQ_CMAP = "Blues"


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2,
    })
