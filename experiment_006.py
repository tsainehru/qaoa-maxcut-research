"""EXPERIMENT 006: paired QAOA tuning budgets with local gate noise.

Run this file in the QAOA_MaxCut_Research PyCharm project.
The default experiment is fixed before outcomes are inspected. It is a small
exploratory simulation, not a hardware or equal-runtime advantage benchmark.
Exact density matrices eliminate training-shot noise. Native cost gates are
exp(-i gamma C_edge), mixers exp(-i beta X); all gates remain even at zero angle.
Each cost gate is followed by independent one-qubit depolarisation on both
endpoints, and each mixer by depolarisation with one tenth the cost rate.
E_q(rho) = (1-q)rho + q (I/2 tensor partial_trace_q(rho)).
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "experiment_006_results"
CHECKPOINTS = [100, 300, 1000]
NOISE_RATES = [0.0, 0.01]
DEPTHS = [1, 2, 3]
SIZES = [6, 7]
DENSITIES = [0.3, 0.5, 0.75]
GRAPHS_PER_CELL = 2
MASTER_SEED = 20261113
TIE_TOLERANCE = 0.005


def stable_seed(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def save_csv(path, rows):
    if (not rows):
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def connected(n, edges):
    seen = {0}
    while (True):
        previous = len(seen)
        for u, v in edges:
            if ((u in seen) or (v in seen)):
                seen.update((u, v))
        if (len(seen) == previous):
            return len(seen) == n


def cut_table(n, edges):
    indices = np.arange(1 << n)
    cuts = np.zeros(1 << n, dtype=int)
    for u, v in edges:
        cuts += ((indices >> u) ^ (indices >> v)) & 1
    return cuts


def make_bank():
    bank = []
    for n in SIZES:
        all_edges = list(itertools.combinations(range(n), 2))
        for density in DENSITIES:
            count = max(n - 1, round(density * len(all_edges)))
            for graph_number in range(GRAPHS_PER_CELL):
                seed = stable_seed(MASTER_SEED, "fresh_graph", n, density, graph_number)
                rng = np.random.default_rng(seed)
                while (True):
                    choices = rng.choice(len(all_edges), count, replace=False)
                    edges = sorted(all_edges[int(i)] for i in choices)
                    if (connected(n, edges)):
                        break
                cuts = cut_table(n, edges)
                bank.append({
                    "graph_id": f"F_n{n}_d{density}_g{graph_number}",
                    "vertices": n, "target_density": density,
                    "actual_density": count / len(all_edges),
                    "graph_seed": seed, "edges": edges,
                    "exact_maxcut": int(cuts.max()),
                    "optimal_bitstrings": int(np.sum(cuts == cuts.max()))
                })
    return bank


class Circuit:
    def __init__(self, graph):
        self.graph = graph
        self.n = graph["vertices"]
        self.size = 1 << self.n
        self.indices = np.arange(self.size)
        self.cuts = cut_table(self.n, graph["edges"])
        self.edge_cuts = [cut_table(self.n, [edge]) for edge in graph["edges"]]
        self.flips = [self.indices ^ (1 << v) for v in range(self.n)]
        self.zeros = [self.indices[(self.indices & (1 << v)) == 0] for v in range(self.n)]
        self.ones = [zero ^ (1 << v) for v, zero in enumerate(self.zeros)]
        self.blocks = [(np.ix_(zero, zero), np.ix_(one, one))
                       for zero, one in zip(self.zeros, self.ones)]

    def depolarise(self, rho, vertex, rate):
        if (rate == 0):
            return rho
        zero_block, one_block = self.blocks[vertex]
        partial = (rho[zero_block] + rho[one_block]) * (rate / 2)
        rho *= 1 - rate
        rho[zero_block] += partial
        rho[one_block] += partial
        return rho

    def probabilities(self, angles, depth, rate):
        if (rate == 0):
            state = np.full(self.size, 1 / math.sqrt(self.size), dtype=complex)
            for gamma, beta in zip(angles[:depth], angles[depth:]):
                state *= np.exp(-1j * gamma * self.cuts)
                for flip in self.flips:
                    state = math.cos(beta) * state - 1j * math.sin(beta) * state[flip]
            return np.abs(state) ** 2
        rho = np.full((self.size, self.size), 1 / self.size, dtype=complex)
        for gamma, beta in zip(angles[:depth], angles[depth:]):
            for edge, edge_cuts in zip(self.graph["edges"], self.edge_cuts):
                phase = np.exp(-1j * gamma * edge_cuts)
                rho *= phase[:, None]
                rho *= phase.conj()[None, :]
                for vertex in edge:
                    self.depolarise(rho, vertex, rate)
            for vertex, flip in enumerate(self.flips):
                cosine = math.cos(beta)
                sine = -1j * math.sin(beta)
                rho = cosine * rho + sine * rho[flip, :]
                rho = cosine * rho + sine.conjugate() * rho[:, flip]
                self.depolarise(rho, vertex, rate / 10)
        return np.real(np.diag(rho)).copy()

    def expected(self, angles, depth, rate):
        probabilities = self.probabilities(angles, depth, rate)
        return float(probabilities @ self.cuts)


def initial_angles(graph_id, depth, start_kind):
    if (start_kind == "linear_ramp"):
        positions = (np.arange(depth) + 0.5) / depth
        return np.concatenate((0.8 * positions, 0.6 * (1 - positions)))
    seed = stable_seed(MASTER_SEED, graph_id, depth, "random_angles")
    rng = np.random.default_rng(seed)
    return np.concatenate((rng.uniform(0, 2 * math.pi, depth),
                           rng.uniform(0, math.pi, depth)))


def optimise(circuit, depth, rate, start_kind, checkpoints):
    initial = initial_angles(circuit.graph["graph_id"], depth, start_kind)
    best_value = -math.inf
    best_angles = initial.copy()
    evaluations = 0
    snapshots = {}
    improvements = []
    started = perf_counter()

    def objective(angles):
        nonlocal best_value, best_angles, evaluations
        value = circuit.expected(angles, depth, rate)
        evaluations += 1
        if (value > best_value):
            best_value = value
            best_angles = np.asarray(angles).copy()
            improvements.append([evaluations, value])
        if (evaluations in checkpoints):
            snapshots[evaluations] = (best_value, best_angles.tolist(), evaluations)
        return -value

    result = minimize(objective, initial, method="Powell",
                      options={"maxfev": max(checkpoints), "xtol": 1e-6, "ftol": 1e-8})
    if ((result.nfev != evaluations) or (evaluations > max(checkpoints))):
        raise AssertionError("Objective evaluation count failed")
    for budget in checkpoints:
        if (budget not in snapshots):
            snapshots[budget] = (best_value, best_angles.tolist(), evaluations)
    records = []
    for budget, (value, angles, actual) in sorted(snapshots.items()):
        probabilities = circuit.probabilities(angles, depth, rate)
        if ((abs(probabilities.sum() - 1) > 1e-9) or (probabilities.min() < -1e-10)):
            raise ArithmeticError("Invalid output distribution")
        expected = float(probabilities @ circuit.cuts)
        if (abs(value - expected) > 1e-8):
            raise AssertionError("Saved angles disagree with recorded cut")
        records.append({
            "graph_id": circuit.graph["graph_id"], "vertices": circuit.n,
            "target_density": circuit.graph["target_density"],
            "depth": depth, "cost_gate_rate": rate, "mixer_gate_rate": rate / 10,
            "start_kind": start_kind, "budget_ceiling": budget,
            "actual_evaluations_at_checkpoint": actual,
            "exact_expected_cut": expected,
            "exact_expected_ratio": expected / circuit.graph["exact_maxcut"],
            "exact_optimal_probability": float(probabilities[circuit.cuts == circuit.cuts.max()].sum()),
            "angles": angles, "initial_angles": initial.tolist(),
            "run_total_evaluations": evaluations,
            "run_converged": bool(result.success), "run_status": int(result.status),
            "run_message": str(result.message),
            "run_seconds": perf_counter() - started
        })
    return records, improvements


def classical_controls(graph):
    n = graph["vertices"]
    neighbours = [[] for _ in range(n)]
    for u, v in graph["edges"]:
        neighbours[u].append(v)
        neighbours[v].append(u)
    rows = []
    for sweeps in [20, 100]:
        for trial in range(30):
            rng = np.random.default_rng(stable_seed(MASTER_SEED, "SA", graph["graph_id"], trial))
            bits = rng.integers(0, 2, size=n)
            current = sum(bits[u] != bits[v] for u, v in graph["edges"])
            best = int(current)
            proposals = n * sweeps
            for step in range(proposals):
                vertex = int(rng.integers(n))
                delta = sum(1 if (bits[vertex] == bits[v]) else -1 for v in neighbours[vertex])
                temperature = 5 * (0.05 / 5) ** (step / max(1, proposals - 1))
                if ((delta >= 0) or (rng.random() < math.exp(delta / temperature))):
                    bits[vertex] ^= 1
                    current += delta
                    best = max(best, int(current))
            checked = sum(bits[u] != bits[v] for u, v in graph["edges"])
            if (checked != current):
                raise AssertionError("Incremental SA update failed")
            rows.append({"graph_id": graph["graph_id"], "sweeps": sweeps, "trial": trial,
                         "proposals": proposals, "final_cut": int(current), "best_cut": best,
                         "exact_maxcut": graph["exact_maxcut"],
                         "final_ratio": current / graph["exact_maxcut"],
                         "best_ratio": best / graph["exact_maxcut"]})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    bank = make_bank()
    if (args.benchmark):
        for n in SIZES:
            graph = next(g for g in bank if ((g["vertices"] == n) and (g["target_density"] == 0.5)))
            circuit = Circuit(graph)
            angles = initial_angles(graph["graph_id"], 3, "random")
            before = perf_counter()
            for _ in range(10):
                circuit.expected(angles, 3, 0.01)
            print(n, "nodes, seconds per depth-3 noisy evaluation:", (perf_counter() - before) / 10)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    protocol = {
        "master_seed": MASTER_SEED, "sizes": SIZES, "target_densities": DENSITIES,
        "graphs_per_cell": GRAPHS_PER_CELL, "depths": DEPTHS, "noise_rates": NOISE_RATES,
        "checkpoints": CHECKPOINTS, "starts": ["random", "linear_ramp"],
        "tie_tolerance_expected_ratio": TIE_TOLERANCE,
        "noise_model": "independent local depolarising replacement after each native cost gate on both endpoints and after each mixer",
        "mixer_rate_factor": 0.1, "all_gates_remain_at_zero_angle": True,
        "initial_state": "ideal plus state", "training_shots": 0, "final_shots": 0,
        "outcome": "exact expected cut divided by exact MaxCut",
        "optimizer": "Powell", "xtol": 1e-6, "ftol": 1e-8,
        "checkpoint_method": "anytime best of one trajectory; early convergence retained",
        "graph_generator": "uniform fixed edge count conditioned on connectedness",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__
    }
    if (manifest_path.exists()):
        previous = json.loads(manifest_path.read_text())
        if (previous["protocol"] != protocol):
            raise ValueError("Existing manifest uses a different protocol")
    else:
        manifest_path.write_text(json.dumps({"protocol": protocol, "status": "running",
                                 "started_utc": datetime.now(timezone.utc).isoformat()}, indent=2))
        (args.output / "graph_bank.json").write_text(json.dumps(bank, indent=2))
    trials_file = args.output / "qaoa_trials.jsonl"
    done = set()
    if (trials_file.exists()):
        for line in trials_file.read_text().splitlines():
            row = json.loads(line)
            done.add((row["graph_id"], row["depth"], row["cost_gate_rate"], row["start_kind"]))
    sa_rows = []
    started = perf_counter()
    with trials_file.open("a", encoding="utf-8") as trial_file:
        for number, graph in enumerate(bank, 1):
            circuit = Circuit(graph)
            for depth in DEPTHS:
                for rate in NOISE_RATES:
                    for start_kind in ["random", "linear_ramp"]:
                        key = (graph["graph_id"], depth, rate, start_kind)
                        if (key in done):
                            continue
                        records, improvements = optimise(circuit, depth, rate, start_kind, CHECKPOINTS)
                        for row in records:
                            row["best_improvements"] = improvements
                            trial_file.write(json.dumps(row) + "\n")
                        trial_file.flush()
                        print("Completed", key, "evaluations", records[-1]["run_total_evaluations"], flush=True)
            sa_rows.extend(classical_controls(graph))
            save_csv(args.output / "sa_trials.csv", sa_rows)
            print("Graphs completed:", number, "/", len(bank), "elapsed seconds:", round(perf_counter() - started), flush=True)
    manifest = json.loads(manifest_path.read_text())
    manifest.update({"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat()})
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("EXPERIMENT 006 COMPLETE", flush=True)


if (__name__ == "__main__"):
    main()
