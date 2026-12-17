"""Plain matplotlib style for the Paper 2 figures (9/8/7 pt text, open frame, 400 dpi)."""
import matplotlib.pyplot as plt
def apply_figure_style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
