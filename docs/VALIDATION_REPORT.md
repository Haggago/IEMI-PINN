# Validation report

## Verdict

**The repository does not yet validate the proposed radiated-IEMI PINN
research approach.** The 2019 paper is context, not a reproduction target.
Tests establish implementation consistency, but the PINN has not been
validated for radiated cable coupling against a converged independent
physical reference.

## Checks completed

### Software and deterministic line reference

The full test suite passes: **44 passed** with the project Python environment.
It covers the PEC-reflected plane-wave expressions, zero-coupling polarization,
line-parameter limits, terminal signs, complex loads, and closed-form transfer
versus the independent SciPy `solve_ivp` reference. This is a verification of
the equations as implemented and of internal consistency; the two solvers share
the same reduced-order assumptions and therefore are not independent physical
validation.

The forced lossy-line and ideal coax PINN artifacts are also benchmarked
against declared references. Those experiments verify surrogate workflows for
manufactured forcing and port-driven TEM propagation. Neither is a radiated
field-coupling test or a shield-braid validation.

The legacy generic checkpoint (`outputs/pinn.pt`) is not validated: its
training targets are formula-generated, its reported sample prediction has no
held-out physical reference, and its training history is not an accuracy
metric. Do not interpret that checkpoint's outputs as induced cable voltage.

### Reduced model versus OpenEMS

The positive-frequency spectrum and peak equations were visually checked
against equations (4)-(5) on page 4 of the background reference. Under the
one-sided Fourier/Parseval convention used here, both expressions contain the
square-root energy normalization implemented in `physics.py`; focused tests
verify that the reconstructed spectrum has the requested energy density and
achieves the corresponding peak. This is a mathematical consistency check,
not an objective to reproduce a paper result.

The retained OpenEMS data has 21 frequencies from 300 MHz to 1.5 GHz for one
unshielded-wire benchmark: a 1 m wire, 1 cm high, 1 mm radius, 50-ohm
terminations, \(\theta=45^\circ\), \(\phi=0^\circ\), p polarization. The
OpenEMS response is renormalized to the incident-field amplitude at the
ground-plane origin. The reduced model places its line origin at the centered
FDTD wire's left endpoint, \(x=-L/2\), applying the corresponding
plane-wave phase shift.

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_agrawal_openems.py \
  --input data/openems_radiated_agrawal.csv \
  --output-dir outputs/radiated_iemi \
  --theta-deg 45 --phi-deg 0 --length-m 1 --height-m 0.01 \
  --wire-radius-m 0.001 --zl-ohm 50 --zr-ohm 50
```

Recomputed results:

| Candidate | Complex relative \(L_2\) | Magnitude relative \(L_2\) | Phase RMSE | Peak-magnitude error |
|---|---:|---:|---:|---:|
| Lossless line | 0.6258 | 0.4653 | 45.93 degrees | 11.72% |
| Copper-loss line | 0.6246 | 0.4645 | 45.81 degrees | 11.83% |

Both candidates fail the project's 10% peak and complex relative \(L_2\)
thresholds. These are internal research acceptance criteria, not thresholds
from the paper. The plot is
[`../outputs/radiated_iemi/openems_agrawal_comparison.png`](../outputs/radiated_iemi/openems_agrawal_comparison.png);
machine-readable metrics are in
[`../outputs/radiated_iemi/openems_agrawal_comparison.json`](../outputs/radiated_iemi/openems_agrawal_comparison.json).

Correcting the phase origin reduced the complex and phase errors but did not
change the magnitude error. This remains a **single-setup comparison**, not a
convergence study. The OpenEMS geometry is a finite PEC plate and a rectangular
PEC conductor, while the
reduced model assumes an infinite PEC plane and an idealized thin circular
wire. The discrepancy cannot yet be attributed uniquely to the line equations,
source normalization, finite geometry, mesh, or time-window effects. No PINN
claim should be made from this comparison.

A subsequent cylindrical-wire lambda/10 study ran the same nine frequencies
and geometry with 20.5 ns and 30 ns windows. Using normalized complex
terminal-transfer and profile responses, the measured changes were:

| Quantity | Complex relative \(L_2\) change | 5% time gate |
|---|---:|---|
| Both terminal transfers | 10.06% | Fail |
| Profile voltage / incident field | 13.52% | Fail |
| Profile current / incident field | 5.05% | Fail |

The two windows used identical geometry and mesh parameters. Solver energy at
the 30 ns endpoint was about 12 dB below its peak and had risen from an earlier
minimum. The fixed-window output is not decay-converged. The paired diagnostic
CSVs and metadata are retained under
[`../data/openems_diagnostics/`](../data/openems_diagnostics/), clearly labeled
as not convergence-certified. The comparison is reproducible with:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_openems_time_windows.py \
  --coarse-response data/openems_diagnostics/radiated-response-lambda10-t20.csv \
  --fine-response data/openems_diagnostics/radiated-response-lambda10-t30.csv \
  --coarse-profile data/openems_diagnostics/radiated-profile-lambda10-t20.csv \
  --fine-profile data/openems_diagnostics/radiated-profile-lambda10-t30.csv
```

A further pairwise check compares the 40 ns and 50 ns windows. The relative
complex \(L_2\) changes are 0.70% for terminal transfer, 0.86% for profile
voltage, and 0.43% for profile current. Together, the 30-to-40 ns and
40-to-50 ns pairs both meet the 5% response-change criterion; however, the
20.5-to-30 ns pair does not. More importantly, the FDTD energy at the 50 ns
endpoint was still about 10.65 dB below its peak, not at the configured
energy-decay termination criterion. These results show recent pairwise
response stability, not a decay-converged reference. The 40-to-50 ns
comparison is reproducible with:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_openems_time_windows.py \
  --coarse-response data/openems_diagnostics/radiated-response-lambda10-t40.csv \
  --fine-response data/openems_diagnostics/radiated-response-lambda10-t50.csv \
  --coarse-profile data/openems_diagnostics/radiated-profile-lambda10-t40.csv \
  --fine-profile data/openems_diagnostics/radiated-profile-lambda10-t50.csv \
  --output-json data/openems_diagnostics/time-window-comparison-t40-to-t50.json
```

All time-window files remain diagnostics only. A first mesh comparison was
then run at the same 40 ns window, geometry, source, frequency grid, and
terminal setup, increasing the free-space resolution from \(\lambda/10\) to
\(\lambda/12\):

| Quantity | Complex relative \(L_2\) change | 5% mesh gate |
|---|---:|---|
| Both terminal transfers | 11.94% | Fail |
| Profile voltage / incident field | 18.03% | Fail |
| Profile current / incident field | 12.43% | Fail |

The comparison validates that metadata matched apart from mesh resolution and
that both runs used the same observation window. It does **not** pass the
declared mesh gate. The machine-readable result is
[`../data/openems_diagnostics/mesh-comparison-lambda10-to-lambda12-t40.json`](../data/openems_diagnostics/mesh-comparison-lambda10-to-lambda12-t40.json).
Reproduce it with:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_openems_meshes.py \
  --coarse-response data/openems_diagnostics/radiated-response-lambda10-t40.csv \
  --fine-response data/openems_diagnostics/radiated-response-lambda12-t40.csv \
  --coarse-profile data/openems_diagnostics/radiated-profile-lambda10-t40.csv \
  --fine-profile data/openems_diagnostics/radiated-profile-lambda12-t40.csv \
  --output-json data/openems_diagnostics/mesh-comparison-lambda10-to-lambda12-t40.json
```

Therefore the OpenEMS result is still **not a converged independent
reference**. A further \(\lambda/12\)-to-\(\lambda/14\) comparison was run at
the same 40 ns window. Non-mesh parameters, solver, and time controls match,
but the relative changes also fail the 5% gate:

| Quantity | Complex relative \(L_2\) change | 5% mesh gate |
|---|---:|---|
| Both terminal transfers | 19.47% | Fail |
| Profile voltage / incident field | 18.13% | Fail |
| Profile current / incident field | 10.68% | Fail |

The successive mesh changes do not demonstrate convergence: the terminal
change grew from 11.94% to 19.47%, while all three \(\lambda/12\)-to-
\(\lambda/14\) metrics remain above threshold. Results and inputs are in
[`../data/openems_diagnostics/mesh-comparison-lambda12-to-lambda14-t40.json`](../data/openems_diagnostics/mesh-comparison-lambda12-to-lambda14-t40.json)
and the paired \(\lambda/14\) response/profile CSVs. Reproduce the comparison
with:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_openems_meshes.py \
  --coarse-response data/openems_diagnostics/radiated-response-lambda12-t40.csv \
  --fine-response data/openems_diagnostics/radiated-response-lambda14-t40.csv \
  --coarse-profile data/openems_diagnostics/radiated-profile-lambda12-t40.csv \
  --fine-profile data/openems_diagnostics/radiated-profile-lambda14-t40.csv \
  --output-json data/openems_diagnostics/mesh-comparison-lambda12-to-lambda14-t40.json
```

The \(\lambda/14\) dataset remains marked
`not_convergence_certified`. Further refinement alone is not yet a justified
next step: first investigate mesh sensitivity around the wire/ground,
discretized geometry, and probe/port definitions, then repeat a controlled
refinement study. Neither the \(\lambda/12\) nor \(\lambda/14\) result is an
acceptable converged reference.

The centered phase origin and probe/terminal conventions are aligned in the
comparison code, but the remaining physical-source alignment is unresolved:
the FDTD model has a finite ground plate, whereas the analytic Agrawal source
assumes an infinite PEC plane. At the \(\lambda/12\), 40 ns setup, the
lossless-line complex relative \(L_2\) error is 87.14%, magnitude error is
65.01%, phase RMSE is 68.60 degrees, and peak error is 6.55%. The copper-loss
line has corresponding errors of 86.87%, 64.97%, 66.62 degrees, and 6.61%.
These results fail the complex-error accuracy gate and show that coordinate
phase correction alone has not aligned the physical source/model.

### Source-conditioned PINN benchmark

The source-conditioned Agrawal PINN is implemented in
`src/iemi_pinn/radiated_pinn.py` and trained by
`scripts/train_radiated_source_pinn.py`. It predicts normalized scattered
voltage/current profiles and includes Agrawal PDE and physical terminal
residuals. The benchmark uses six training angle cases, one held-out angle
case, 21 frequencies, and grouped frequency train/validation/test splits. Its
targets come from the reduced model's SciPy `solve_ivp` solver, so this is a
surrogate benchmark, not independent electromagnetic validation.

For the recorded 1,200-epoch run (seed 2026), validation selected the
pretraining checkpoint at epoch 526. Physics fine-tuning reduced validation
PDE loss from \(3.69\times10^{-3}\) to \(1.04\times10^{-3}\), but slightly
worsened mean validation profile relative \(L_2\) from 0.788 to 0.801. On
grouped held-out frequencies, the pretraining PINN mean profile relative
\(L_2\) was 0.553 versus 0.478 for linear-frequency interpolation. On the
held-out angle, the PINN error was 0.875. These results do not show a PINN
advantage; the best validation checkpoint is not the physics-finetuned model.
Results are saved locally under
`outputs/radiated_source_pinn_phase_comparison/` and are regenerated with:

```bash
PYTHONPATH=src .venv/bin/python scripts/train_radiated_source_pinn.py \
  --output-dir outputs/radiated_source_pinn_phase_comparison
```

The comparison to `solve_ivp` verifies neural approximation only; it cannot
establish that the source model or reduced transmission-line assumptions are
physically correct.

### OpenEMS-supervised PINN diagnostic

A separate pipeline now converts the full-wave profile CSVs into normalized
PINN targets, holds out complete frequency groups, and compares against
complex linear-frequency interpolation. It requires passing time and mesh
evidence for the same final profile before training can be labeled
mesh/time-gate-passed. The following run deliberately used
`--allow-unconverged-reference`, because the \(\lambda/12\) reference failed
the mesh gate above; its results are diagnostic, not validation:

```bash
PYTHONPATH=src .venv/bin/python scripts/train_openems_radiated_pinn.py \
  --profiles-csv data/openems_diagnostics/radiated-profile-lambda12-t40.csv \
  --output-dir outputs/openems_radiated_pinn_lambda12_t40_diagnostic \
  --epochs 1200 --batch-size 32 --allow-unconverged-reference
```

For this one angle/geometry, the 9-frequency grid was split into 5 training,
2 validation, and 2 held-out test frequencies. On the held-out frequencies,
the PINN's mean profile relative \(L_2\) error was 1.314, versus 0.945 for
linear interpolation. Voltage errors were 1.706 versus 1.358, and current
errors were 0.921 versus 0.532. Validation mean profile error was 1.567.
Physics fine-tuning achieved a small boundary residual but did not make the
PINN more accurate than interpolation. This is a negative diagnostic result:
the source-conditioned Agrawal PINN has not demonstrated predictive benefit
against the full-wave data.

The target normalization converts each profile by its recorded reference
field, then uses the analytic p-polarized field factor at the reference point
to express it per incident \(E_0\). Because the finite-plate reference field
has not itself been aligned to the infinite-plane source, this conversion is
another reason the dataset cannot yet support physical validation.

## Corrections made during validation

- Corrected the synthetic common-mode impedance approximation to
  \(Z_c \simeq (Z_0/2\pi)\ln(4h/d)\). At \(h=1\) cm and \(d=2\) mm this gives
  approximately 179.7 ohms, consistent with the paper's approximately
  179-ohm reference.
- Corrected the one-sided positive-frequency worst-case spectrum
  normalization. Tests now check that its integrated energy is the requested
  energy density and that its reconstructed voltage reaches the reported peak.
- Corrected sensitivity CDFs to use each sampled angle case's peak voltage,
  not the maximum of an already aggregated parameter row. The individual
  angle draws (\(\theta,\phi,\eta\)) are retained in the sample CSVs.
- Made the plane-wave phase origin explicit in the reduced line model and
  corrected the OpenEMS comparison for its centered wire geometry.
- Added a reusable time-window comparison script that checks normalized
  terminal and profile responses against the 5% project criterion.

The synthetic coupling-length function remains a workflow surrogate; its
voltage values cannot support physical cable-response conclusions. Agreement
with the paper's CDFs is neither available nor required.

## Research acceptance requirements

1. Complete and verify physically justified source models for the unshielded
   and shielded cable cases. For the shielded branch, obtain traceable shield
   transfer impedance, exterior shield current, and grounding definitions.
2. Resolve the remaining OpenEMS comparison discrepancy with consistent
   geometry, source normalization, and terminal definitions; then demonstrate
   numerical convergence of the independent reference.
3. Train a source-conditioned PINN against that validated reference, enforcing
   the governing PDE and physical boundary/source conditions.
4. Evaluate complete held-out physical configurations against both the
   conventional solver and a non-neural baseline; report profile, waveform,
   peak-response, physical-residual, generalization, and compute-cost metrics.
5. Use the validated PINN/reference pair to study worst-case response,
   sensitivity, and uncertainty for declared input distributions. The
   background paper's exact distributions and CDF values are optional
   comparisons, not success criteria.
