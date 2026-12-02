# IEMI-PINN

Reproducible research code for studying worst-case wideband radiated
intentional electromagnetic interference (IEMI) in unshielded and shielded
cables with a Physics-Informed Neural Network (PINN).

**Background reference:** Tao Liang, Giordano Spadacini, Flavia Grassi, and Sergio A.
Pignari, “Worst-Case Wideband Radiated IEMI for Unshielded and Shielded Cables:
A Statistical Analysis of the Main Influencing Parameters,” IEEE Transactions
on Electromagnetic Compatibility, 61(4), 2019, DOI:
10.1109/TEMC.2019.2909824.

The paper motivates the physical problem and provides useful context for
coupling mechanisms and uncertain parameters. **The research goal is not to
reproduce its solver, parameter study, or published CDFs.** The goal is to
develop and rigorously validate a PINN-based approach for the broader
unshielded and shielded radiated-IEMI problem.

## Scope and scientific boundary

The repository currently contains:

1. a reduced unshielded field-to-line model and deterministic reference solve;
2. line-equation PINN demonstrations plus a source-conditioned unshielded
   Agrawal PINN benchmark;
3. exploratory wideband angle sampling and sensitivity pipelines;
4. an OpenEMS comparison path for an unshielded cable geometry;
5. initial unit tests and reproducible command-line workflows.

The source-conditioned unshielded Agrawal PINN and its training workflow are
now present, but it has only been benchmarked against the reduced model's
`solve_ivp` reference; it is not a validated physical predictor. The shielded
radiated-IEMI branch still needs a traceable shield transfer-impedance and
external-current model. `coupling_length()` remains a **synthetic workflow
surrogate**; its outputs are not physical predictions. Validation is against
the selected governing model and independent numerical references, not
against the paper's numerical results.

The current implementation, literature review, and staged validation plan are
documented in [`docs/RESEARCH_ASSESSMENT.md`](docs/RESEARCH_ASSESSMENT.md).
The manufactured-source lossy-line benchmark and its results are documented
in [`docs/FORCED_LOSSY_TL_BENCHMARK.md`](docs/FORCED_LOSSY_TL_BENCHMARK.md).
The Stage 1 audit and research framing are in
[`docs/REPOSITORY_AUDIT.md`](docs/REPOSITORY_AUDIT.md),
[`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md),
[`docs/RESEARCH_PROBLEM.md`](docs/RESEARCH_PROBLEM.md), and
[`docs/RESEARCH_DECISIONS.md`](docs/RESEARCH_DECISIONS.md).
The selected unshielded field-to-line model and its physical assumptions are
documented in [`docs/FIELD_TO_LINE_COUPLING.md`](docs/FIELD_TO_LINE_COUPLING.md)
and [`docs/PHYSICAL_MODEL.md`](docs/PHYSICAL_MODEL.md).
The source-conditioned PINN and current validation gates/results are described
in [`docs/VALIDATION_REPORT.md`](docs/VALIDATION_REPORT.md).
The controlled radiated-PINN diagnosis, ablations, final grouped evaluation,
and their scientific limitations are documented in
[`docs/RADIATED_PINN_ROOT_CAUSE_DIAGNOSIS.md`](docs/RADIATED_PINN_ROOT_CAUSE_DIAGNOSIS.md)
and [`docs/RADIATED_PINN_GENERALIZATION_RESULTS.md`](docs/RADIATED_PINN_GENERALIZATION_RESULTS.md).

## Physics formulation

For a lossless multiconductor line, the frequency-domain telegrapher equations
are

\[
\frac{dV}{dz}+j\omega L'I=E_s,\qquad
\frac{dI}{dz}+j\omega C'V=0.
\]

The legacy synthetic PINN approximates

\[
\mathcal N_\theta(z/L,\omega,L,h,\theta,\phi,\eta,Z_L,Z_R,S)
\rightarrow[\Re V,\Im V,\Re I,\Im I].
\]

Training minimizes a normalized PDE residual plus an analytic
boundary-matching/data term. The shield flag in that legacy network belongs
to a synthetic coupling response; braided-shield transfer impedance is not
yet implemented. A separate source-conditioned unshielded PINN models the
scattered-voltage Agrawal equations and physical load conditions described in
the field-to-line derivation.

For a one-sided positive-frequency convention, an energy-normalized
worst-case field spectrum can be defined as

\[
\widehat E_i(\omega)
=\sqrt{\frac{\pi Z_0 W_0}{\int_{\omega_1}^{\omega_2}
|\widehat L(\omega)|^2\,d\omega}}\,
\widehat L^*(\omega)e^{-j\omega t_0},
\qquad
V_{L,\mathrm{worst}}
=\sqrt{\frac{Z_0W_0}{\pi}
\int_{\omega_1}^{\omega_2}|\widehat L(\omega)|^2\,d\omega}.
\]

These formulas assume a one-sided positive-frequency integral paired with its
conjugate negative-frequency spectrum. They are tested for both energy
normalization and the achieved peak. The equations provide one useful
worst-case objective; the research may adopt other physically justified
excitation constraints and response objectives.

## Installation

Python 3.9+ is recommended.

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Apple/Mac with PyTorch CPU support works with the default requirements.

## Quick start

```bash
# Reproducible synthetic parameter dataset
make data

# Train the PINN
make train

# Train/evaluate the source-conditioned unshielded line PINN
PYTHONPATH=src .venv/bin/python scripts/train_radiated_source_pinn.py

# Produce the sample prediction
make evaluate

# Run parameter sweeps and CDF plots
make sensitivity

# Run a bounded, exploratory OpenEMS pilot (requires OpenEMS)
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py \
  --theta-deg 45 --wire-radius-m 0.005 --wire-shape rectangular \
  --cells-per-wavelength 10 --frequency-points 5 --max-time-ns 15 \
  --output data/openems_wire_response_pilot.csv

# Aggregate multi-condition OpenEMS CSVs and fit a held-out-angle surrogate
.venv/bin/python scripts/aggregate_openems_datasets.py \
  --input /tmp/openems-load50.csv /tmp/openems-load180.csv
.venv/bin/python scripts/train_openems_surrogate.py \
  --input data/openems_wire_response_expanded.csv \
  --validation-angle 45 --test-angle 75

# Run unit tests
make test
```

To check whether two fixed OpenEMS windows are stable, compare their
normalized terminal and profile responses. This check is diagnostic; it does
not replace a mesh-convergence study:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_openems_time_windows.py \
  --coarse-response /path/to/short-window.csv \
  --fine-response /path/to/long-window.csv \
  --coarse-profile /path/to/short-window-profile.csv \
  --fine-profile /path/to/long-window-profile.csv
```

For a mesh comparison, keep geometry, source, frequency grid, and time window
fixed while increasing `cells_per_wavelength`:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_openems_meshes.py \
  --coarse-response /path/to/lambda10-response.csv \
  --fine-response /path/to/lambda12-response.csv \
  --coarse-profile /path/to/lambda10-profile.csv \
  --fine-profile /path/to/lambda12-profile.csv \
  --output-json /path/to/mesh-comparison.json
```

The OpenEMS-profile PINN trainer groups complete frequencies into training,
validation, and test splits and compares against complex linear-frequency
interpolation. It requires passing time- and mesh-comparison JSONs that both
identify the training profile file as their `fine_profile`; bypass this only
for explicitly diagnostic experiments:

```bash
PYTHONPATH=src .venv/bin/python scripts/train_openems_radiated_pinn.py \
  --profiles-csv /path/to/converged-profile.csv \
  --time-evidence /path/to/time-comparison.json \
  --mesh-evidence /path/to/mesh-comparison.json \
  --output-dir outputs/openems_radiated_pinn
```

To analyze the recorded reduced-model and OpenEMS diagnostic results, generate
frequency-grouped error tables, convergence plots, and a Markdown report:

```bash
.venv/bin/python scripts/analyze_radiated_pinn.py
```

The dashboard, report, data, and figures are written to
`outputs/radiated_pinn_data_analysis/`; open `dashboard.html` in a browser to
view the results. Statistical summaries use frequency groups as the
independent units; the current OpenEMS diagnostic has only two held-out
frequencies, so it intentionally reports descriptive differences without
p-values or confidence intervals. The report also flags that the OpenEMS
target is not mesh-convergence-certified.

Outputs are written to `outputs/`; the sample data CSV is in `data/`.
The generated CDFs use individual, seeded angle-sample responses at fixed
parameter settings. They are synthetic-model illustrations, not reproduced
paper CDFs or physical cable-response predictions. The default `make train`
command is a legacy synthetic PINN
demonstration; its prediction is not a validated radiated-IEMI result.
The optional solver-backed prototype and its assumptions are described in
[`docs/OPENEMS_SIMULATION.md`](docs/OPENEMS_SIMULATION.md).

## Repository structure

```text
configs/       reproducible experiment settings
docs/          paper mapping and assumptions
notebooks/     end-to-end workflow
scripts/       data, training, evaluation, and sensitivity entry points
src/iemi_pinn/ modular implementation
tests/         focused physical and model tests
paper.pdf      locally supplied source PDF (not tracked by Git)
paper.txt      extracted source text (not tracked by Git)
```

## Research target and role of the reference paper

The paper is background for the cable-coupling problem, not an acceptance
target. Its bandwidth, energy density, angle distributions, and cable cases
may be used as initial benchmark scenarios, but matching its exact numerical
values or reproducing its FIT/TL/MoM workflow is not required. The research
acceptance criteria are:

- derive and state a consistent field-to-line or field-to-Maxwell model for
  unshielded and shielded cables;
- verify the implementation against analytical limits and independent,
  numerically converged electromagnetic/transmission-line references;
- compare the source-conditioned PINN with conventional solver and
  interpolation baselines on held-out physical configurations;
- evaluate worst-case response, sensitivity, generalization, physical
  consistency, and computation cost with declared uncertainty assumptions.

The paper's reported results can be cited as context or used for optional
sanity checks where definitions align; they are not required numerical targets.

## Validation status

- The deterministic field-to-line model agrees with its independent IVP
  reference within the unit-test tolerance. This verifies internal line-solver
  consistency, not the physical validity of the reduced model.
- With the corrected phase origin, the single OpenEMS comparison still fails
  the model gate: complex relative L2 error is about 0.626, magnitude relative
  L2 error about 0.465, phase RMSE about 45.9 degrees, and peak-magnitude
  error about 11.7%. Later 30-to-40 ns and 40-to-50 ns response pairs meet the
  5% time-change gate, but 20.5-to-30 ns does not and solver energy remains
  above the decay termination threshold at 50 ns. A same-time lambda/10 to
  lambda/12 mesh comparison fails: terminal transfer changes 11.9%, profile
  voltage 18.0%, and profile current 12.4%. A lambda/12 to lambda/14
  comparison also fails at 19.5%, 18.1%, and 10.7%, respectively. The
  sequence does not demonstrate convergence; both finer datasets remain
  diagnostic, not validated references.
- The source-conditioned PINN's best grouped held-out-frequency profile error
  is 0.553, worse than linear interpolation at 0.478; the best validation
  checkpoint precedes physics fine-tuning. These earlier runs are
  reduced-model approximation results, not full-wave physical validation.
- The later controlled study identifies training-only z-score input
  normalization as a promising reduced-model improvement: final
  known-angle frequency-test error is 0.5295, versus 0.5866 for linear
  interpolation and 0.6739 for the PINN control. The same test frequencies
  and held-out angle appeared in earlier repository diagnostics, so this is
  not a pristine blinded evaluation; the result is not physical validation.
  See [`docs/RADIATED_PINN_GENERALIZATION_RESULTS.md`](docs/RADIATED_PINN_GENERALIZATION_RESULTS.md)
  and the [full controlled-results dashboard](results/radiated_pinn_final_evaluation/dashboard.html),
  with versioned CSV/figure snapshots in `results/radiated_pinn_final_evaluation/`.
- A new OpenEMS-supervised diagnostic PINN was tested on two held-out
  frequencies, but its mean profile error (1.314) was worse than linear
  interpolation (0.945). Its OpenEMS reference fails the mesh gate, so these
  results do not validate the model.
- The generic PINN, synthetic response, and their derived voltage values are
  exploratory only and are not validated radiated-IEMI predictions. The
  shielded IEMI pathway remains unvalidated because braided-shield transfer
  impedance and external shield current are unavailable.
- Full validation record: [`docs/VALIDATION_REPORT.md`](docs/VALIDATION_REPORT.md).
- Evidence-based assessment of accuracy, physical consistency, generalization,
  numerical reliability, robustness, and efficiency:
  [`docs/PINN_ASSESSMENT.md`](docs/PINN_ASSESSMENT.md).
- Pre-training diagnosis of the radiated PINN's generalization failures and
  proposed controlled experiment protocol:
  [`docs/RADIATED_PINN_ROOT_CAUSE_DIAGNOSIS.md`](docs/RADIATED_PINN_ROOT_CAUSE_DIAGNOSIS.md).

## Limitations

- No 3D geometry or braided shield transfer impedance.
- Terminal loads are resistive in the current implementation.
- Training uses a normalized, lossless line surrogate.
- Synthetic angle-sample CDFs are suitable for workflow verification, not
  scientific predictions of physical cable responses.
