"""Reproduce SA using full cut recomputation rather than incremental updates."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "experiment_006_results"


def main(results=RESULTS):
    bank = {g["graph_id"]: g for g in json.loads((results / "graph_bank.json").read_text())}
    rows = list(csv.DictReader((results / "sa_trials.csv").open()))
    for row in rows:
        graph = bank[row["graph_id"]]
        seed_text = "|".join(map(str, [20261113, "SA", row["graph_id"], int(row["trial"])]))
        seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        n = graph["vertices"]
        bits = rng.integers(0, 2, size=n)
        def score(values):
            return sum(values[u] != values[v] for u, v in graph["edges"])
        current = score(bits)
        best = current
        proposals = n * int(row["sweeps"])
        for step in range(proposals):
            vertex = int(rng.integers(n))
            candidate = bits.copy()
            candidate[vertex] ^= 1
            value = score(candidate)
            delta = value - current
            temperature = 5 * (0.05 / 5) ** (step / (proposals - 1))
            if ((delta >= 0) or (rng.random() < math.exp(delta / temperature))):
                bits = candidate
                current = value
                best = max(best, current)
        if ((int(current) != int(row["final_cut"])) or (int(best) != int(row["best_cut"]))):
            raise AssertionError("Independent SA replay failed")
    report = {"status": "verified", "replayed_sa_runs": len(rows),
              "method": "full candidate cut recomputation, independent of incremental update"}
    (results / "sa_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if (__name__ == "__main__"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    main(args.results)
