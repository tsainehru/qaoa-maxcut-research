# Angle Tuning and QAOA Circuit Depth for Max-Cut

An exploratory simulation by Sai Nehru Tatavarthi. I studied whether giving the angle optimiser more evaluations changes which QAOA circuit depth looks best under simulated gate noise. I compared depths 1 to 3 on twelve sampled six- and seven-node graphs, using exact cuts and simulated annealing as reference points.

At the primary noise setting, the selected depth at 100 and 1,000 evaluations was the same on all twelve graphs when the optimiser could use either a random start or a deterministic ramp. With random starts alone, nine graphs changed depth. The conclusion depends on the way the circuit angles are initialised and compared.

![Effect of initialisation on depth choice](paper_results/figure_2_initialisation.png)

## Check the saved run

Use Python 3.12 and run from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest test_experiment_006 -v
python analyze_experiment_006.py
python verify_sa_006.py
```

The repository includes the graph bank, raw primary trials, and the derived figures. The analysis commands reconstruct the 432 saved QAOA checkpoints and verify the simulated annealing trials. The detailed procedure and follow-up run order are in [the experiment notes](experiment_006_README.md).

## Repeat or extend the simulation

Run `python experiment_006.py --benchmark` for a short runtime check. On a fresh working copy, `python experiment_006.py --output benchmark_results` reruns the primary experiment in a separate output directory. Pass `--results benchmark_results` to both verification scripts to audit that run. Full reruns take longer than the saved-run checks.

The noise model is simulated and the results apply to this small graph sample. The study measures tuning and depth selection under the stated protocol.
