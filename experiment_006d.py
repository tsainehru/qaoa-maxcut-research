"""Stability and alternate-optimiser checks for the stronger-noise follow-up."""

import json
from pathlib import Path
from experiment_006 import Circuit, optimise
from experiment_006c import fit_cobyla


BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "experiment_006d_results"


def main():
    OUTPUT.mkdir(exist_ok=True)
    bank = {g["graph_id"]: g for g in json.loads((BASE / "experiment_006_results/graph_bank.json").read_text())}
    previous = [json.loads(line) for line in (BASE / "experiment_006c_results/trials.jsonl").read_text().splitlines()]
    strong = [r for r in previous if ((r["method"] == "Powell") and (r["budget_ceiling"] == 1000))]
    (OUTPUT / "protocol.json").write_text(json.dumps({
        "scope": "exploratory follow-up stability, same graphs and stronger channel",
        "rate": 0.03, "ceiling": 5000,
        "selection": "all stronger-noise capped Powell trajectories; reuse converged trajectories",
        "additional_optimizer": "COBYLA with unchanged ramp start and settings at rate 0.03"
    }, indent=2))
    records = []
    for row in strong:
        if (row["run_converged"]):
            records.append({**row, "budget_ceiling": 5000, "reused_converged": True})
        else:
            circuit = Circuit(bank[row["graph_id"]])
            fitted, _ = optimise(circuit, row["depth"], 0.03, row["start_kind"], [1000, 5000])
            if (abs(fitted[0]["exact_expected_cut"] - row["exact_expected_cut"]) > 1e-9):
                raise AssertionError("Stronger-noise prefix failed")
            records.append({**fitted[-1], "method": "Powell", "reused_converged": False})
            print("Stronger-noise extension:", row["graph_id"], row["depth"], row["start_kind"], flush=True)
    for graph in bank.values():
        for depth in [1, 2, 3]:
            records.extend(fit_cobyla(Circuit(graph), depth, 0.03))
        (OUTPUT / "trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        print("Stronger-noise alternate-optimizer graph:", graph["graph_id"], flush=True)
    (OUTPUT / "complete.json").write_text(json.dumps({"status": "complete", "rows": len(records)}))


if (__name__ == "__main__"):
    main()
