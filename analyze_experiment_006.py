"""Recompute saved circuit distributions independently and report paired effects."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "experiment_006_results"


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def independent_probabilities(graph, angles, depth, rate):
    n = graph["vertices"]
    size = 2 ** n
    indices = np.arange(size)
    rho = np.ones((size, size), dtype=complex) / size
    bits = [(indices >> v) & 1 for v in range(n)]
    flips = [indices ^ (1 << v) for v in range(n)]
    signs = [1 - 2 * b for b in bits]
    def pauli_channel(matrix, vertex, q):
        flip = flips[vertex]
        sign = signs[vertex]
        x = matrix[np.ix_(flip, flip)]
        z = sign[:, None] * matrix * sign[None, :]
        y = sign[:, None] * x * sign[None, :]
        return (1 - 3 * q / 4) * matrix + q / 4 * (x + y + z)
    for layer in range(depth):
        for u, v in graph["edges"]:
            edge_cut = (bits[u] != bits[v]).astype(int)
            delta = edge_cut[:, None] - edge_cut[None, :]
            rho *= np.exp(-1j * angles[layer] * delta)
            rho = pauli_channel(pauli_channel(rho, u, rate), v, rate)
        beta = angles[depth + layer]
        for vertex in range(n):
            flip = flips[vertex]
            c = math.cos(beta)
            s = math.sin(beta)
            # Expanded U rho U dagger, separate from the production rotations.
            rho = c * c * rho + s * s * rho[np.ix_(flip, flip)] + (
                1j * c * s * (rho[:, flip] - rho[flip, :]))
            rho = pauli_channel(rho, vertex, rate / 10)
    if (np.max(np.abs(rho - rho.conj().T)) > 1e-9):
        raise AssertionError("Density matrix lost Hermiticity")
    return np.real(np.diag(rho))


def exact_cuts(graph):
    n = graph["vertices"]
    return np.array([sum(((index >> u) & 1) != ((index >> v) & 1)
                        for u, v in graph["edges"]) for index in range(2 ** n)])


def bootstrap_mean(values, seed=20261113):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()),
            "ci_low": float(np.quantile(means, 0.025)),
            "ci_high": float(np.quantile(means, 0.975))}


def main(results=RESULTS):
    manifest = json.loads((results / "manifest.json").read_text())
    if (manifest["status"] != "complete"):
        raise ValueError("Wait for the fixed experiment to finish")
    graphs = json.loads((results / "graph_bank.json").read_text())
    bank = {graph["graph_id"]: graph for graph in graphs}
    rows = [json.loads(line) for line in (results / "qaoa_trials.jsonl").read_text().splitlines()]
    expected_count = len(graphs) * 3 * 2 * 2 * 3
    if (len(rows) != expected_count):
        raise AssertionError((len(rows), expected_count))
    identities = {(r["graph_id"], r["depth"], r["cost_gate_rate"], r["start_kind"], r["budget_ceiling"]) for r in rows}
    if (len(identities) != len(rows)):
        raise AssertionError("Duplicate records")
    maximum_error = 0
    selected = {}
    trajectory = defaultdict(list)
    for number, row in enumerate(rows, 1):
        graph = bank[row["graph_id"]]
        cuts = exact_cuts(graph)
        if (cuts.max() != graph["exact_maxcut"]):
            raise AssertionError("Incorrect exact optimum")
        probabilities = independent_probabilities(graph, row["angles"], row["depth"], row["cost_gate_rate"])
        if ((abs(probabilities.sum() - 1) > 1e-9) or (probabilities.min() < -1e-10)):
            raise AssertionError("Invalid independently reconstructed probabilities")
        value = float(probabilities @ cuts)
        error = abs(value - row["exact_expected_cut"])
        maximum_error = max(maximum_error, error)
        if (error > 1e-8):
            raise AssertionError("Independent circuit reconstruction disagrees")
        if (abs(float(probabilities[cuts == cuts.max()].sum()) - row["exact_optimal_probability"]) > 1e-8):
            raise AssertionError("Incorrect optimum probability")
        key = (row["graph_id"], row["depth"], row["cost_gate_rate"], row["budget_ceiling"])
        if ((key not in selected) or (row["exact_expected_cut"] > selected[key]["exact_expected_cut"])):
            selected[key] = row
        trajectory[key[:3] + (row["start_kind"],)].append(row)
        if (number % 50 == 0):
            print("Independently checked distributions:", number, "/", len(rows), flush=True)
    for values in trajectory.values():
        ordered = sorted(values, key=lambda r: r["budget_ceiling"])
        if (any(a["exact_expected_cut"] > b["exact_expected_cut"] + 1e-9 for a, b in zip(ordered, ordered[1:]))):
            raise AssertionError("Anytime incumbent decreased")
    aggregate = []
    for noise in [0.0, 0.01]:
        for depth in [1, 2, 3]:
            for budget in [100, 300, 1000]:
                values = [selected[(g, depth, noise, budget)]["exact_expected_ratio"] for g in bank]
                aggregate.append({"noise": noise, "depth": depth, "budget": budget, "graphs": len(values),
                                  **bootstrap_mean(values)})
    comparisons = []
    for graph_id in bank:
        for noise in [0.0, 0.01]:
            short = {p: selected[(graph_id, p, noise, 100)]["exact_expected_ratio"] for p in [1, 2, 3]}
            long = {p: selected[(graph_id, p, noise, 1000)]["exact_expected_ratio"] for p in [1, 2, 3]}
            short_depth = min(p for p in short if (max(short.values()) - short[p] <= 0.005))
            long_depth = min(p for p in long if (max(long.values()) - long[p] <= 0.005))
            comparisons.append({
                "graph_id": graph_id, "noise": noise,
                "short_depth": short_depth, "long_depth": long_depth,
                "short_layer_gain": short[3] - short[2],
                "long_layer_gain": long[3] - long[2],
                "budget_change_in_layer_gain": (long[3] - long[2]) - (short[3] - short[2]),
                "reference_regret_of_short_depth": max(long.values()) - long[short_depth]
            })
    fixed = []
    for graph_id, graph in bank.items():
        cuts = exact_cuts(graph)
        for depth in [1, 2, 3]:
            ideal = selected[(graph_id, depth, 0.0, 1000)]
            noisy = selected[(graph_id, depth, 0.01, 1000)]
            fixed_cut = float(independent_probabilities(graph, ideal["angles"], depth, 0.01) @ cuts)
            fixed.append({"graph_id": graph_id, "depth": depth,
                          "ideal_ratio": ideal["exact_expected_ratio"],
                          "fixed_ideal_angles_noisy_ratio": fixed_cut / graph["exact_maxcut"],
                          "noisy_retuned_ratio": noisy["exact_expected_ratio"],
                          "fixed_angle_loss": (ideal["exact_expected_cut"] - fixed_cut) / graph["exact_maxcut"],
                          "retuning_change": (noisy["exact_expected_cut"] - fixed_cut) / graph["exact_maxcut"]})
    noise_comparisons = [r for r in comparisons if (r["noise"] == 0.01)]
    ideal_comparisons = [r for r in comparisons if (r["noise"] == 0)]
    interaction = [n["budget_change_in_layer_gain"] - i["budget_change_in_layer_gain"]
                   for n, i in zip(noise_comparisons, ideal_comparisons)]
    summary = {
        "graph_count": len(bank), "optimizer_trajectories": len(trajectory),
        "checkpoint_rows": len(rows), "independent_probability_checks": len(rows),
        "max_expected_cut_reconstruction_error": maximum_error,
        "bootstrap_note": "Percentile 95% bootstrap over 12 sampled graphs pooled; exploratory, not stratified population inference.",
        "noise_depth_choices_changed": sum(r["short_depth"] != r["long_depth"] for r in noise_comparisons),
        "ideal_depth_choices_changed": sum(r["short_depth"] != r["long_depth"] for r in ideal_comparisons),
        "noise_budget_change_in_layer_gain": bootstrap_mean([r["budget_change_in_layer_gain"] for r in noise_comparisons]),
        "ideal_budget_change_in_layer_gain": bootstrap_mean([r["budget_change_in_layer_gain"] for r in ideal_comparisons]),
        "noise_by_budget_interaction": bootstrap_mean(interaction),
        "unique_training_evaluations": sum(v[0]["run_total_evaluations"] for v in trajectory.values()),
        "trajectories_converged": sum(v[0]["run_converged"] for v in trajectory.values()),
        "per_start_noise_choice_changes": {},
        "native_gate_count_per_layer": {g["graph_id"]: len(g["edges"]) + g["vertices"] for g in graphs},
        "status": "verified"
    }
    for start in ["random", "linear_ramp"]:
        lookup = {(r["graph_id"], r["depth"], r["cost_gate_rate"], r["budget_ceiling"]): r
                  for r in rows if (r["start_kind"] == start)}
        changes = 0
        for graph_id in bank:
            choices = []
            for budget in [100, 1000]:
                values = {p: lookup[(graph_id, p, 0.01, budget)]["exact_expected_ratio"] for p in [1, 2, 3]}
                choices.append(min(p for p in values if (max(values.values()) - values[p] <= 0.005)))
            changes += choices[0] != choices[1]
        summary["per_start_noise_choice_changes"][start] = changes
    sa = list(csv.DictReader((results / "sa_trials.csv").open()))
    summary["sa"] = {}
    for sweeps in [20, 100]:
        values = [r for r in sa if (int(r["sweeps"]) == sweeps)]
        summary["sa"][sweeps] = {
            "runs": len(values),
            "mean_terminal_ratio": float(np.mean([float(r["final_ratio"]) for r in values])),
            "mean_best_ratio": float(np.mean([float(r["best_ratio"]) for r in values])),
            "terminal_optimal_runs": sum(int(r["final_cut"]) == int(r["exact_maxcut"]) for r in values),
            "best_optimal_runs": sum(int(r["best_cut"]) == int(r["exact_maxcut"]) for r in values)
        }
    save_csv(results / "qaoa_depth_summary.csv", aggregate)
    save_csv(results / "depth_choices.csv", comparisons)
    save_csv(results / "fixed_angle_controls.csv", fixed)
    (results / "verified_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if (__name__ == "__main__"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    main(args.results)
