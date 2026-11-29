# Repository audit

## Snapshot

- Repository: `IEMI-PINN`
- Branch: `main`
- Audited baseline: commit `bf543cbe62b127564e0b60c8de44fe41d344d511`
- Worktree was clean at audit time.
- The full test suite last passed with 16 tests. The generated benchmark artifacts
  and assumptions are documented in
  [`FORCED_LOSSY_TL_BENCHMARK.md`](FORCED_LOSSY_TL_BENCHMARK.md) and
  [`OPENEMS_SIMULATION.md`](OPENEMS_SIMULATION.md).

## Implemented components and evidence

| Component | Current implementation | Evidence and scope |
|---|---|---|
| Synthetic coupling/CDF baseline | `src/iemi_pinn/physics.py`, `data.py` | `coupling_length()` explicitly describes itself as a synthetic, reciprocity-inspired response. Its CDFs are workflow tests, not paper results. |
| Generic PINN | `src/iemi_pinn/model.py`, `losses.py`, `training.py` | Lossless telegrapher residual and formula-generated targets. It is not trained on measured or field-solver-derived cable profiles. |
| Port-driven OpenEMS coax | `scripts/generate_openems_coax.py`, `scripts/train_openems_coax_pinn.py` | Ideal PEC/PTFE coax; frequency-held-out profiles. It verifies profile extraction and a modeled TEM solution, not external-field coupling. |
| Plane-wave wire simulation | `scripts/generate_openems_dataset.py` | Bare PEC wire over finite PEC ground, with port spectra. Optional axial voltage/current probes are available; the 15 ns coarse pilot was only about 15 dB below peak energy and is not converged validation. |
| Forced lossy-line benchmark | `scripts/train_forced_lossy_tl_pinn.py` | Manufactured distributed source, SciPy ODE reference, 50-ohm endpoints, train/validation/test frequency groups. Verifies a surrogate workflow, not an IEMI source model. |
| Sensitivity workflow | `scripts/sensitivity.py`, `src/iemi_pinn/data.py` | Parameter sweeps are currently over the synthetic coupling function; they do not establish physical Sobol indices for the paper's cable system. |
| Statistical reference | Existing synthetic Monte Carlo workflow | Not a physically matched reference for the 2019 article's 100,000-angle study. |

## Scientifically established

- A complex forced lossy-line BVP can be solved independently with SciPy for
  the documented manufactured source and endpoint convention.
- The source-aware PINN predicts the three held-out test profiles with complex
  relative \(L_2\) errors 0.1904 (voltage) and 0.1525 (current), versus
  0.3035 and 0.2048 for frequency interpolation. Validation is mixed:
  interpolation is slightly better there. The small split does not establish
  robust generalization.
- The ideal coax OpenEMS profile experiment reports 3.32%/3.88% PINN profile
  errors for voltage/current versus 42.84%/42.86% for interpolation, while
  S11 RMSE is worse for the PINN. Those results are restricted to its
  port-driven PEC/PTFE setup.
- The 2019 paper's problem is radiated-field coupling and statistical
  worst-case terminal voltage; it combines a reciprocity-based coupling
  formulation with FIT for the unshielded case and TL/MoM for shielded coax.

## Preliminary or missing

- The synthetic coupling function is not a recovered FIT/TL/MoM transfer
  function.
- The current generic PINN targets are constructed, and its line residual is
  lossless.
- The forced lossy-line source is prescribed rather than derived from a
  physical incident field.
- The wire OpenEMS pilot is unshielded, coarse, time-truncated, and not
  convergence-certified. The coax OpenEMS model is port-driven and ideal.
- No validated braided-shield transfer impedance, external shield-current
  model, field-to-line source, shield-bond model, physical voltage CDF, PCE,
  Bayesian worst-case search, or physical Sobol analysis is implemented.
- No accuracy or cost comparison with the 2019 physical pipeline is presently
  possible.

## Physical and numerical gap

The missing bridge is

\[
\text{incident field and cable geometry}
\longrightarrow
\text{consistent distributed field-to-line source}
\longrightarrow
\text{lossy line response with shield/terminal conditions}.
\]

Before extending the PINN or adding uncertainty methods, select and derive a
field-to-line formulation, define its reference potentials and signs, and
validate its sources and boundaries against analytical and independent
numerical cases. See [`RESEARCH_PROBLEM.md`](RESEARCH_PROBLEM.md) and
[`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md).
