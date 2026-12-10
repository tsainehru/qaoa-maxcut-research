"""Audit follow-ups and create figures from raw saved results."""

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_experiment_006 import independent_probabilities, exact_cuts, bootstrap_mean


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "experiment_006_results"
PAPER = BASE / "paper_results"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def choose(rows):
    selected = {}
    for row in rows:
        key = (row["graph_id"], row["depth"], row["cost_gate_rate"], row["budget_ceiling"])
        if ((key not in selected) or (row["exact_expected_ratio"] > selected[key]["exact_expected_ratio"])):
            selected[key] = row
    return selected


def depth_choice(selected, graph, rate, budget, tolerance=0.005):
    values = {p: selected[(graph, p, rate, budget)]["exact_expected_ratio"] for p in [1, 2, 3]}
    return min(p for p in values if (max(values.values()) - values[p] <= tolerance))


def canonical(graph):
    n = graph["vertices"]
    return min(tuple(sorted(tuple(sorted((p[u], p[v]))) for u, v in graph["edges"]))
               for p in itertools.permutations(range(n)))


def main():
    PAPER.mkdir(exist_ok=True)
    graphs = json.loads((RESULTS / "graph_bank.json").read_text())
    bank = {g["graph_id"]: g for g in graphs}
    primary = read_rows(RESULTS / "qaoa_trials.jsonl")
    extended = read_rows(BASE / "experiment_006b_results" / "extended_trials.jsonl")
    sensitivity_manifest = json.loads((BASE / "experiment_006c_results" / "manifest.json").read_text())
    if (sensitivity_manifest["status"] != "complete"):
        raise ValueError("Sensitivity experiment not complete")
    sensitivity = read_rows(BASE / "experiment_006c_results" / "trials.jsonl")
    if (len(sensitivity) != 432):
        raise AssertionError("Incomplete sensitivity records")
    max_error = 0
    for row in extended + sensitivity:
        graph = bank[row["graph_id"]]
        probs = independent_probabilities(graph, row["angles"], row["depth"], row["cost_gate_rate"])
        difference = abs(float(probs @ exact_cuts(graph)) - row["exact_expected_cut"])
        max_error = max(max_error, difference)
        if (difference > 1e-8):
            raise AssertionError("Follow-up independent reconstruction failed")
    base = choose(primary)
    extended_by_start = {(r["graph_id"], r["depth"], r["cost_gate_rate"], r["start_kind"]): r
                         for r in extended if (r["budget_ceiling"] == 5000)}
    high_rows = []
    for row in primary:
        if (row["budget_ceiling"] != 1000):
            continue
        key = (row["graph_id"], row["depth"], row["cost_gate_rate"], row["start_kind"])
        high_rows.append({**extended_by_start.get(key, row), "budget_ceiling": 5000})
    combined = choose(high_rows)
    effects = []
    for graph in bank:
        for rate in [0.0, 0.01]:
            for p in [1, 2, 3]:
                effects.append({"graph": graph, "rate": rate, "depth": p,
                                "gain": combined[(graph, p, rate, 5000)]["exact_expected_ratio"] -
                                        base[(graph, p, rate, 1000)]["exact_expected_ratio"]})
    if (min(r["gain"] for r in effects) < -1e-9):
        raise AssertionError("Reference selection lost a previously available candidate")
    stronger = choose([r for r in sensitivity if (r["method"] == "Powell")])
    cobyla = choose([r for r in sensitivity if (r["method"] == "COBYLA")])
    canonical_groups = defaultdict(list)
    for graph in graphs:
        canonical_groups[(graph["vertices"], canonical(graph))].append(graph["graph_id"])
    primary_comparisons = list(csv.DictReader((RESULTS / "depth_choices.csv").open()))
    interactions = {}
    for graph in bank:
        zero = next(r for r in primary_comparisons if ((r["graph_id"] == graph) and (float(r["noise"]) == 0)))
        noisy = next(r for r in primary_comparisons if ((r["graph_id"] == graph) and (float(r["noise"]) == 0.01)))
        interactions[graph] = float(noisy["budget_change_in_layer_gain"]) - float(zero["budget_change_in_layer_gain"])
    group_values = [float(np.mean([interactions[g] for g in members])) for members in canonical_groups.values()]
    details = {
        "independent_followup_distributions_checked": len(extended) + len(sensitivity),
        "followup_max_expected_cut_reconstruction_error": max_error,
        "unlabelled_structures": len(canonical_groups),
        "structure_groups": list(canonical_groups.values()),
        "equal_structure_weighted_interaction_sensitivity": bootstrap_mean(group_values),
        "primary_choices_at_100": {g: depth_choice(base, g, 0.01, 100) for g in bank},
        "extended_selected_gain_by_depth": {},
        "extended_depth_changes_from_1000": {},
        "stronger_noise_choice_changes_100_to_1000": sum(depth_choice(stronger, g, 0.03, 100) != depth_choice(stronger, g, 0.03, 1000) for g in bank),
        "stronger_noise_depths_100": {g: depth_choice(stronger, g, 0.03, 100) for g in bank},
        "stronger_noise_depths_1000": {g: depth_choice(stronger, g, 0.03, 1000) for g in bank},
        "cobyla_choice_changes": {},
        "ramp_powell_choice_changes": {},
        "fixed_controls": {}
    }
    for rate in [0.0, 0.01]:
        details["extended_depth_changes_from_1000"][rate] = sum(
            depth_choice(base, g, rate, 1000) != depth_choice(combined, g, rate, 5000) for g in bank)
        details["cobyla_choice_changes"][rate] = sum(
            depth_choice(cobyla, g, rate, 100) != depth_choice(cobyla, g, rate, 1000) for g in bank)
        for p in [1, 2, 3]:
            changes = [r["gain"] for r in effects if ((r["rate"] == rate) and (r["depth"] == p))]
            details["extended_selected_gain_by_depth"][f"{rate}_{p}"] = {"mean": float(np.mean(changes)), "max": max(changes)}
    fixed = list(csv.DictReader((RESULTS / "fixed_angle_controls.csv").open()))
    for p in [1, 2, 3]:
        details["fixed_controls"][p] = {
            "mean_fixed_angle_loss": float(np.mean([float(r["fixed_angle_loss"]) for r in fixed if (int(r["depth"]) == p)])),
            "mean_retuning_change": float(np.mean([float(r["retuning_change"]) for r in fixed if (int(r["depth"]) == p)]))
        }
    for tolerance in [0, 0.001, 0.005, 0.01]:
        details.setdefault("tie_threshold_sensitivity", {})[tolerance] = sum(
            depth_choice(base, g, 0.01, 100, tolerance) != depth_choice(base, g, 0.01, 1000, tolerance) for g in bank)
    (PAPER / "followup_audit.json").write_text(json.dumps(details, indent=2))
    # Exact graph-average expectations; lines show anytime checkpoints, not shots.
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    for ax, rate, title in zip(axes, [0, 0.01], ["Without gate noise", "Local gate noise q = 0.01"]):
        for p, color, marker in zip([1, 2, 3], ["#444444", "#2166ac", "#b35806"], ["o", "s", "^"]):
            values = [np.mean([base[(g, p, rate, b)]["exact_expected_ratio"] for g in bank]) for b in [100, 300, 1000]]
            ax.plot([100, 300, 1000], values, color=color, marker=marker, label=f"{p} layer" + ("s" if (p != 1) else ""))
        ax.set_xscale("log")
        ax.set_xticks([100, 300, 1000], ["100", "300", "1000"])
        ax.set_xlabel("Evaluation ceiling per starting strategy")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean expected cut / exact maximum cut")
    axes[0].set_ylim(0.7, 1.0)
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PAPER / "figure_1_budget_depth.png", dpi=240)
    plt.close(fig)
    # Per-graph paired depth gain, displaying the negative and positive axes.
    fig, ax = plt.subplots(figsize=(9, 4.3))
    labels = []
    for index, graph in enumerate(bank):
        random_rows = [r for r in primary if ((r["graph_id"] == graph) and (r["start_kind"] == "random"))]
        for subset, offset, color, marker, label in [
            (choose(random_rows), -0.12, "#777777", "o", "Random start"),
            (base, 0.12, "#2166ac", "s", "Better of random and ramp")
        ]:
            for budget, alpha in [(100, 0.35), (1000, 1.0)]:
                gain = subset[(graph, 3, 0.01, budget)]["exact_expected_ratio"] - subset[(graph, 2, 0.01, budget)]["exact_expected_ratio"]
                ax.scatter(index + offset, gain, color=color, marker=marker, alpha=alpha,
                           label=f"{label}, {budget} evaluations" if (index == 0) else None)
        labels.append(graph.replace("F_n", "").replace("_d", " / ").replace("_g", " / "))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Expected ratio at depth 3 minus depth 2")
    ax.set_xlabel("Graph identifier shown as nodes / target density / draw")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(PAPER / "figure_2_initialisation.png", dpi=240)
    plt.close(fig)
    print(json.dumps(details, indent=2))


if (__name__ == "__main__"):
    main()
