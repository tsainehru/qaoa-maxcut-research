# Experiment 006

This is a small exploratory simulation with exact expected objectives. It does not use IBM hardware, finite-shot training or a hardware-calibrated noise model.

## Run order

Run the following from the QAOA_MaxCut_Research project with its virtual environment.

1. python -m unittest test_experiment_006 -v
2. python experiment_006.py
3. python analyze_experiment_006.py
4. python verify_sa_006.py
5. python experiment_006b.py
6. python experiment_006c.py
7. python finalize_experiment_006.py
8. python experiment_006d.py
9. python audit_stronger_noise_006.py

Install requirements_experiment_006.txt if needed. Existing raw Experiment 003–005C files are preserved.

## What each experiment means

006 fixes twelve connected fixed-edge-count graph draws before inspecting their QAOA outputs. Sizes are 6 and 7, target densities 0.3,0.5,0.75, and there are two draws per cell. Master seed20261113 and graph identities are in graph_bank.json. The initial plan considered eight nodes, but a runtime benchmark was used to fix six and seven before scientific runs. No eight-node outcomes were used.

At depths1–3 and channel strength0/.01, two starts are followed at checkpoints100/300/1000. These are anytime bests of one trajectory, with early convergence retained. Primary output picks the better of a random and a deterministic ramp start. A depth within0.005 ratio of the best is tied and the shallowest tied depth is selected.

Gate noise is the replacement channel E_v(rho)=(1−q)rho+q(I_v/2 tensor Tr_v rho). It follows each native cost gate on each endpoint, and each single-qubit mixer at rateq/10. All gate locations remain at zero angles. State preparation is ideal; there is no compilation model, readout noise or shot noise in the main experiment. Sorted edge order defines the gate order.

006B is a post-primary stability check: rerun all fourteen capped primary trajectories to5000, verify the first1000 improvement-history prefix, and retain the130 already converged trajectories. Always retain BOTH starting candidates when aggregating reference results.

006C is a post-primary sensitivity check: q=.03 Powell, both starts; COBYLA q=0/.01, ramp start. 006D extends capped stronger-noise Powell trajectories to5000 and adds COBYLA atq=.03. These use the same bank; they are not independent confirmation.

## Checks actually performed

- Three meaningful simulator unit checks: full matrix exponentials with independent Pauli channels, enumerated cuts, and the uniform independent-readout identity.
- All432 primary checkpoint distributions independently reconstructed.
- All474 saved006B/C distributions independently reconstructed.
- All180 saved006D distributions independently reconstructed.
- All720 SA runs replayed with full candidate-cut recomputation.
- The original1000-call histories reproduced for every006B extension.
- Exact graph optima, probability normalisation, incumbent monotonicity and uniqueness of checkpoint identities checked.
- Canonical relabelling found9 unlabelled structures among12 graph draws. Equal-structure weighting was a sensitivity check.

The source scripts produce JSON audit receipts and figures directly from saved rows. The 95% intervals are percentile bootstrap over sampled graphs, with10,000 draws. They are exploratory summaries of the tested mixture, not a population scaling guarantee.

## Verified findings

Atq=.01 the two-start selected depth stayed at3 for every sampled graph at100 and1000 evaluations, and stayed the same in the5000-ceiling check. Random-only choices changed on9graphs. A 0.01 rather than0.005 tie tolerance changed three primary choices; do not claim threshold-independent stability.

Atq=.03 the two-start Powell depth choice changed on5graphs from100to1000 and none from1000to5000. COBYLA from the ramp produced no budget-induced depth changes. Describe this as dependence on the tuning protocol.

SA found an optimum at least once in359/360runs at20sweeps and360/360at100sweeps; terminal optima were352/360and359/360. These are reference results, not equal-resource quantum/classical rankings.
