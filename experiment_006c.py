"""Declared follow-up sensitivity checks after the primary Experiment 006.

1. Both starts under a stronger cost-gate channel q=0.03 using Powell.
2. The same ramp start under COBYLA for q=0 and q=0.01.
These checks are exploratory follow-ups on the same graphs.
"""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from experiment_006 import Circuit, initial_angles, optimise


BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR / "experiment_006c_results"


def fit_cobyla(circuit, depth, rate):
    initial = initial_angles(circuit.graph["graph_id"], depth, "linear_ramp")
    best_value = -math.inf
    best_angles = initial.copy()
    evaluations = 0
    snapshots = {}
    def objective(angles):
        nonlocal best_value, best_angles, evaluations
        value = circuit.expected(angles, depth, rate)
        evaluations += 1
        if (value > best_value):
            best_value = value
            best_angles = np.array(angles).copy()
        if (evaluations in [100, 300, 1000]):
            snapshots[evaluations] = (best_value, best_angles.tolist(), evaluations)
        return -value
    result = minimize(objective, initial, method="COBYLA",
                      options={"maxiter": 1000, "rhobeg": 0.5, "tol": 1e-6})
    if ((evaluations != result.nfev) or (evaluations > 1000)):
        raise AssertionError("COBYLA accounting failed")
    records = []
    for budget in [100, 300, 1000]:
        value, angles, actual = snapshots.get(budget, (best_value, best_angles.tolist(), evaluations))
        records.append({
            "graph_id": circuit.graph["graph_id"], "depth": depth, "cost_gate_rate": rate,
            "start_kind": "linear_ramp", "method": "COBYLA", "budget_ceiling": budget,
            "actual_evaluations_at_checkpoint": actual,
            "exact_expected_cut": value,
            "exact_expected_ratio": value / circuit.graph["exact_maxcut"],
            "angles": angles, "run_total_evaluations": evaluations,
            "run_converged": bool(result.success), "run_message": str(result.message)
        })
    return records


def main():
    OUTPUT.mkdir(exist_ok=True)
    graphs = json.loads((BASE_DIR / "experiment_006_results" / "graph_bank.json").read_text())
    manifest = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "post-primary same-bank sensitivity, not an independent confirmation",
        "stronger_noise": {"cost_gate_rate": 0.03, "mixer_gate_rate": 0.003,
                           "optimizer": "Powell", "starts": ["random", "linear_ramp"]},
        "alternative_optimizer": {"method": "COBYLA", "start": "linear_ramp",
                                  "rates": [0.0, 0.01], "rhobeg": 0.5, "tol": 1e-6},
        "checkpoints": [100, 300, 1000],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    trials_path = OUTPUT / "trials.jsonl"
    done = set()
    if (trials_path.exists()):
        done = {(r["graph_id"], r["depth"], r["cost_gate_rate"], r["start_kind"], r["method"])
                for r in map(json.loads, trials_path.read_text().splitlines())}
    for graph in graphs:
        circuit = Circuit(graph)
        for depth in [1, 2, 3]:
            for start in ["random", "linear_ramp"]:
                key = (graph["graph_id"], depth, 0.03, start, "Powell")
                if (key not in done):
                    records, _ = optimise(circuit, depth, 0.03, start, [100, 300, 1000])
                    for row in records:
                        row["method"] = "Powell"
                        with trials_path.open("a") as file:
                            file.write(json.dumps(row) + "\n")
            for rate in [0.0, 0.01]:
                key = (graph["graph_id"], depth, rate, "linear_ramp", "COBYLA")
                if (key not in done):
                    for row in fit_cobyla(circuit, depth, rate):
                        with trials_path.open("a") as file:
                            file.write(json.dumps(row) + "\n")
        print("Sensitivity graph completed:", graph["graph_id"], flush=True)
    manifest.update({"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat()})
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if (__name__ == "__main__"):
    main()
