"""Verify stronger-noise sensitivity results and plot their measured depth gains."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_experiment_006 import independent_probabilities, exact_cuts
from finalize_experiment_006 import read_rows, choose, depth_choice


BASE = Path(__file__).resolve().parent


def main():
    graphs = json.loads((BASE / "experiment_006_results/graph_bank.json").read_text())
    bank = {g["graph_id"]: g for g in graphs}
    followup = read_rows(BASE / "experiment_006c_results/trials.jsonl")
    stability = read_rows(BASE / "experiment_006d_results/trials.jsonl")
    if (len(stability) != 180):
        raise AssertionError("Incomplete stronger-noise audit")
    max_error = 0
    for row in stability:
        graph = bank[row["graph_id"]]
        probs = independent_probabilities(graph, row["angles"], row["depth"], row["cost_gate_rate"])
        error = abs(float(probs @ exact_cuts(graph)) - row["exact_expected_cut"])
        max_error = max(error, max_error)
        if (error > 1e-8):
            raise AssertionError("Stronger-noise reconstruction failed")
    powell = choose([r for r in followup if (r["method"] == "Powell")])
    high = choose([r for r in stability if (r.get("method") != "COBYLA")])
    cobyla = choose([r for r in stability if (r.get("method") == "COBYLA")])
    rows = []
    for g in bank:
        rows.append({
            "graph_id": g,
            "powell_short_depth": depth_choice(powell, g, 0.03, 100),
            "powell_long_depth": depth_choice(powell, g, 0.03, 1000),
            "powell_reference_depth": depth_choice(high, g, 0.03, 5000),
            "cobyla_short_depth": depth_choice(cobyla, g, 0.03, 100),
            "cobyla_long_depth": depth_choice(cobyla, g, 0.03, 1000),
            "powell_short_gain": powell[(g, 3, 0.03, 100)]["exact_expected_ratio"] - powell[(g, 2, 0.03, 100)]["exact_expected_ratio"],
            "powell_long_gain": powell[(g, 3, 0.03, 1000)]["exact_expected_ratio"] - powell[(g, 2, 0.03, 1000)]["exact_expected_ratio"],
            "cobyla_short_gain": cobyla[(g, 3, 0.03, 100)]["exact_expected_ratio"] - cobyla[(g, 2, 0.03, 100)]["exact_expected_ratio"],
            "cobyla_long_gain": cobyla[(g, 3, 0.03, 1000)]["exact_expected_ratio"] - cobyla[(g, 2, 0.03, 1000)]["exact_expected_ratio"]
        })
    gains = [high[(g, p, 0.03, 5000)]["exact_expected_ratio"] - powell[(g, p, 0.03, 1000)]["exact_expected_ratio"]
             for g in bank for p in [1, 2, 3]]
    if (min(gains) < -1e-9):
        raise AssertionError("Reference lost a prior candidate")
    report = {
        "status": "verified", "independent_saved_distribution_checks": len(stability),
        "max_reconstruction_error": max_error,
        "powell_depth_changes_100_to_1000": sum(r["powell_short_depth"] != r["powell_long_depth"] for r in rows),
        "powell_depth_changes_1000_to_5000": sum(r["powell_reference_depth"] != r["powell_long_depth"] for r in rows),
        "max_selected_reference_gain": max(gains),
        "cobyla_depth_changes_100_to_1000": sum(r["cobyla_short_depth"] != r["cobyla_long_depth"] for r in rows),
        "powell_changed_graphs": [r["graph_id"] for r in rows if (r["powell_short_depth"] != r["powell_long_depth"])],
        "cobyla_changed_graphs": [r["graph_id"] for r in rows if (r["cobyla_short_depth"] != r["cobyla_long_depth"])],
        "mean_powell_layer_gain_100": float(np.mean([r["powell_short_gain"] for r in rows])),
        "mean_powell_layer_gain_1000": float(np.mean([r["powell_long_gain"] for r in rows])),
        "mean_cobyla_layer_gain_100": float(np.mean([r["cobyla_short_gain"] for r in rows])),
        "mean_cobyla_layer_gain_1000": float(np.mean([r["cobyla_long_gain"] for r in rows])),
        "per_depth_powell_100": {p: float(np.mean([powell[(g, p, 0.03, 100)]["exact_expected_ratio"] for g in bank])) for p in [1, 2, 3]},
        "per_depth_powell_1000": {p: float(np.mean([powell[(g, p, 0.03, 1000)]["exact_expected_ratio"] for g in bank])) for p in [1, 2, 3]}
    }
    out = BASE / "paper_results"
    (out / "stronger_noise_audit.json").write_text(json.dumps(report, indent=2))
    with (out / "stronger_noise_depths.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.6), sharey=True)
    x = np.arange(len(rows))
    for ax, method, color in zip(axes, ["powell", "cobyla"], ["#2166ac", "#b35806"]):
        low = np.array([r[f"{method}_short_gain"] for r in rows])
        high_values = np.array([r[f"{method}_long_gain"] for r in rows])
        ax.vlines(x, low, high_values, color=color, alpha=0.55, linewidth=1)
        ax.scatter(x, low, facecolors="white", edgecolors=color, s=30, label="100 evaluations")
        ax.scatter(x, high_values, color=color, s=30, marker="s", label="1000 evaluations")
        ax.axhline(0.005, color="#777777", linestyle=":", linewidth=1, label="0.005 tie tolerance")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title("Powell, better of both starts" if (method == "powell") else "COBYLA, ramp start")
        ax.set_xticks(x, [str(i + 1) for i in x])
        ax.set_xlabel("Graph draw number in bank order")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Expected ratio at depth 3 minus depth 2")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Stronger local gate noise q = 0.03", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "figure_3_stronger_noise.png", dpi=240)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if (__name__ == "__main__"):
    main()
