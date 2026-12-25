import json
from pathlib import Path

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
notebook = json.loads((folder.parent / "notebooks/flight_delay_prediction.ipynb").read_text())


def scores(source):
    cell = next(c for c in notebook["cells"] if source in "".join(c["source"]))
    table = "".join(cell["outputs"][-1]["data"]["text/plain"])
    rows = {}
    for line in table.splitlines()[2:]:
        name, mae, rmse, _ = line.rsplit(maxsplit=3)
        rows[name] = float(mae), float(rmse)
    return rows


candidates = scores("leaderboard = scores(model_results)")
validation = scores("morning_model = clone(final_model)")
test = scores("test_results = pd.DataFrame")
ink, slate, blue, teal = "#172D47", "#50657C", "#416C9A", "#00776D"

fig, (models, history) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.48, 1]})
fig.subplots_adjust(left=0.077, right=0.976, top=0.79, bottom=0.16, wspace=0.20)
for ax in (models, history):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#E9EEF4", linewidth=1)
    ax.tick_params(length=0, labelsize=12, colors=slate, pad=6)
    ax.set_xlabel("MAE (minutes)", fontsize=14, color=ink, labelpad=8)

models.set_title("Eight models on the same flights", loc="left", fontsize=17, weight="bold", color=ink, pad=44)
models.text(0, 1.075, "October and November validation", transform=models.transAxes, fontsize=14, color=slate)
models.set(xlim=(11.65, 18.05), ylim=(41.82, 43.05), xticks=range(12, 19), yticks=[42, 42.3, 42.6, 42.9])
models.set_ylabel("RMSE (minutes)", fontsize=14, color=ink, labelpad=7)

labels = [
    ("LightGBM L1", "LightGBM L1", 12.62, 42.48),
    ("HistGB", "HistGB", 12.62, 42.24),
    ("CatBoost", "CatBoost", 12.62, 41.94),
    ("SGD MAE", "SGD (MAE)", 13.00, 42.88),
    ("LightGBM L2", "LightGBM L2", 15.92, 41.92),
    ("Случайный лес", "Random forest", 16.79, 42.17),
    ("Дерево", "Decision tree", 16.91, 42.41),
    ("Ridge", "Ridge", 17.21, 42.64),
]
for key, label, x, y in labels:
    point = candidates[key]
    best = key == "LightGBM L1"
    color = teal if best else blue
    models.scatter(*point, s=80 if best else 52, color=color, edgecolor="white", zorder=3)
    models.annotate(label, point, (x, y), ha="left" if x > point[0] else "right", va="center",
                    fontsize=13, color=teal if best else ink, weight="bold" if best else "normal",
                    arrowprops=dict(arrowstyle="-", color=color, shrinkB=4, lw=1.3))

history.set_title("Effect of aircraft history", loc="left", fontsize=17, weight="bold", color=ink, pad=44)
history.text(0, 1.075, "LightGBM with fixed settings", transform=history.transAxes, fontsize=14, color=slate)
history.set(xlim=(11.4, 14.65), ylim=(-0.40, 1.64), xticks=[12, 13, 14], yticks=[])
for y, label, results in [(1, "Validation", validation), (0, "December test", test)]:
    before = results["Без истории за день"][0]
    after = results["Итоговая модель"][0]
    history.text(11.4, y+0.44, label, color=ink, fontsize=14, weight="bold")
    history.annotate("", (after, y), (before, y), arrowprops=dict(
        arrowstyle="-|>", color=teal, mutation_scale=18, lw=2.2, shrinkA=7, shrinkB=7))
    for value, name, color in [(after, "With", teal), (before, "Without", slate)]:
        history.scatter(value, y, color=color, s=82, zorder=3)
        history.text(value, y+0.105, f"{value:.3f}", ha="center", color=color, fontsize=15, weight="bold")
        history.text(value, y-0.21, name, ha="center", color=color, fontsize=13)

fig.savefig(folder / "model_comparison.png", dpi=180, facecolor="white")
