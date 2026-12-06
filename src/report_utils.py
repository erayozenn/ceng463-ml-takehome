"""Saving tables (CSV + LaTeX) and figures in one consistent style."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import FIGURES, ROOT, TABLES  # noqa: E402

# categorical slots 1-4 of the validated default palette (dataviz skill; CVD check passed 2026-11-28)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2 = "#191919", "#666666"

# Display names: figures use the same model names as the tables and the text.
DISPLAY = {"LR": "Logistic regression", "GaussianNB": "Gaussian NB", "CategoricalNB": "Categorical NB",
           "kNN": "k-NN", "Dummy": "Dummy", "DecisionTree": "Decision tree", "RandomForest": "Random forest",
           "AdaBoost": "AdaBoost", "GradientBoosting": "Gradient boosting"}
FIG_W = 6.5   # inches = \textwidth of the report; figures drawn at this width are included at 100%,
#               so the font sizes below are the printed sizes (body text is 11 pt, captions 10 pt)
SMALL = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "legend.fontsize": 7}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save_table(df, name, caption, index=True, float_format="%.3f"):
    """Write results/tables/<name>.csv and <name>.tex (booktabs)."""
    df.to_csv(TABLES / f"{name}.csv", index=index)
    tex = df.to_latex(index=index, float_format=float_format, caption=caption, label=f"tab:{name}",
                      escape=True, position="htbp")
    tex = tex.replace("\\begin{table}[htbp]", "\\begin{table}[htbp]\n\\centering\\small")
    (TABLES / f"{name}.tex").write_text(tex, encoding="utf-8")


def save_fig(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def save_summary(name, payload):
    path = ROOT / "results" / f"{name}_summary.json"
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
