"""Extend every capped Experiment 006 trajectory to a 5000-evaluation ceiling.

This is a follow-up stability check on the same exploratory graph bank.
Converged trajectories are reused, not labelled independent new experiments.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from experiment_006 import Circuit, optimise


BASE_DIR = Path(__file__).resolve().parent
SOURCE = BASE_DIR / "experiment_006_results"
OUTPUT = BASE_DIR / "experiment_006b_results"


def main():
    OUTPUT.mkdir(exist_ok=True)
    graphs = {g["graph_id"]: g for g in json.loads((SOURCE / "graph_bank.json").read_text())}
    original = [json.loads(line) for line in (SOURCE / "qaoa_trials.jsonl").read_text().splitlines()]
    final = [row for row in original if (row["budget_ceiling"] == 1000)]
    protocol = {"reference_ceiling": 5000, "intermediate_checkpoint": 3000,
                "selection": "every trajectory not converged at the original 1000 ceiling",
                "paired_prefix_tolerance": 1e-9, "scope": "same-bank post-pilot stability check",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "original_source_sha256": json.loads((SOURCE / "manifest.json").read_text())["protocol"]["source_sha256"]}
    manifest_path = OUTPUT / "manifest.json"
    if (not manifest_path.exists()):
        manifest_path.write_text(json.dumps({"protocol": protocol, "status": "running",
                                 "started_utc": datetime.now(timezone.utc).isoformat()}, indent=2))
    additions = []
    file_path = OUTPUT / "extended_trials.jsonl"
    if (file_path.exists()):
        additions = [json.loads(line) for line in file_path.read_text().splitlines()]
    done = {(r["graph_id"], r["depth"], r["cost_gate_rate"], r["start_kind"]) for r in additions}
    for row in final:
        key = (row["graph_id"], row["depth"], row["cost_gate_rate"], row["start_kind"])
        if ((row["run_converged"]) or (key in done)):
            continue
        circuit = Circuit(graphs[row["graph_id"]])
        records, improvements = optimise(circuit, row["depth"], row["cost_gate_rate"], row["start_kind"], [1000, 3000, 5000])
        if (abs(records[0]["exact_expected_cut"] - row["exact_expected_cut"]) > 1e-9):
            raise AssertionError("The original 1000-evaluation result did not reproduce")
        previous = row["best_improvements"]
        prefix = [r for r in improvements if (r[0] <= 1000)]
        if ((len(previous) != len(prefix)) or
            (any((a[0] != b[0]) or (abs(a[1] - b[1]) > 1e-9) for a, b in zip(previous, prefix)))):
            raise AssertionError("Original improvement history was not reproduced")
        for record in records:
            record["prefix_verified"] = True
            additions.append(record)
            with file_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
        print("Extended", key, "to", records[-1]["run_total_evaluations"],
              "converged", records[-1]["run_converged"], flush=True)
    manifest = json.loads(manifest_path.read_text())
    manifest.update({"status": "complete", "original_trajectories": len(final),
                     "reused_converged": sum(r["run_converged"] for r in final),
                     "extended_trajectories": len(additions) // 3,
                     "new_executed_objective_calls": sum(r["run_total_evaluations"] for r in additions if (r["budget_ceiling"] == 5000)),
                     "completed_utc": datetime.now(timezone.utc).isoformat()})
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if (__name__ == "__main__"):
    main()
