# Radiated PINN generalization: pre-training diagnosis

## Status and scope

This report diagnoses the saved reduced-model and OpenEMS PINN runs before
any new model training. It is the historical pre-training diagnosis, not the
final experimental report. The approved validation-only baselines, controlled
ablations, and grouped final evaluation were subsequently completed; see
[`RADIATED_PINN_GENERALIZATION_RESULTS.md`](RADIATED_PINN_GENERALIZATION_RESULTS.md)
for updated findings and the explicit test-exposure caveat.

The inference-only diagnostic is reproducible with:

```bash
.venv/bin/python scripts/diagnose_radiated_pinn.py
```

It reads the existing metrics and checkpoints, regenerates the reduced
`solve_ivp` profiles, and writes tables to
`outputs/radiated_pinn_root_cause_diagnostics/`. It does not update weights or
write to the existing model/result directories. The loss-gradient
measurements in this original report are deterministic single-batch probes at
the saved checkpoints, not gradients recorded during the original optimization
trajectory. The later multi-batch diagnostics are in the results report.

## Executive diagnosis

There is no single demonstrated cause. The evidence supports a combination:

1. **The OpenEMS training set is severely data-limited** (five training
   frequencies, nine spatial probes per frequency, one angle and geometry)
   and is not a suitable physical-validation target because its mesh and
   fixed-time response have not converged.
2. **The reduced-model PINN is not simply overfitting.** Its error remains
   substantial on training profiles as well as held-out profiles. Sparse
   joint angle/frequency coverage and a smooth scalar-frequency `tanh` network
   are plausible limitations, but spectral bias and capacity have not yet
   been isolated by controlled experiments.
3. **Physics and data objectives can pull in different parameter directions.**
   A fixed-batch gradient probe finds the weighted PDE gradient larger than
   the data gradient for both saved PINN types. The reduced-model boundary
   gradient opposes the data gradient, especially after physics fine-tuning.
   This makes loss balancing a credible contributor, not a proven sole cause.
4. **The real/imaginary output representation is already present.** The
   network has four real outputs for scattered-voltage real/imaginary parts
   and current real/imaginary parts. Repeating that as an ablation would not
   test a new representation; a distinct experiment would need to alter the
   loss, phase handling, or output parameterization.
5. **The OpenEMS mismatch cannot be attributed to PINN architecture alone.**
   Finite-ground/source differences, finite-record DFT extraction, port/probe
   definitions, and the failed convergence gates remain confounders.

**Provisional recommendation:** keep the existing pretraining checkpoint as
the reduced-model control; use linear interpolation as the current
frequency-holdout baseline; do not select a new PINN configuration yet; and
do not optimize against the current OpenEMS reference as though it were
ground truth.

## 1. Data, splits, and model inputs

### Reduced Agrawal-line benchmark

The saved benchmark uses one 1 m, 1 cm-high, 1 mm-radius wire with 50-ohm
loads and a lossless line model. `solve_ivp` generates the targets for 33
uniform positions per profile. There are 21 frequencies from 300 MHz to
1.5 GHz in 60 MHz increments.

| Split | Frequencies (MHz) | Angle cases |
|---|---|---|
| Train | 300, 420, 540, 600, 720, 840, 900, 1020, 1140, 1200, 1320, 1440, 1500 | Six cases below |
| Validation | 480, 780, 1080, 1380 | Same six training cases |
| Test | 360, 660, 960, 1260 | Same six training cases |
| Angle holdout | All 21 frequencies | (theta, phi, eta) = (45, 0, 90) degrees |

Training angles are (15,0,45), (30,90,90), (60,0,90), (75,90,45),
(30,0,135), and (60,90,45) degrees. Thus there are 78 training
angle-frequency profiles (2,574 supervised rows), but only 78 distinct
parameter configurations; the 33 spatial samples in a profile are correlated,
not independent configurations. The test frequencies are interleaved between
training frequencies, making interpolation a particularly relevant baseline.
The single held-out angle tests one unseen joint configuration, not a
representative angular distribution.

The position grid spacing is 0.03125 m, about one-sixth of the free-space
wavelength at 1.5 GHz. During physics fine-tuning, each epoch draws up to 512
training rows and replaces their positions with uniform random positions;
this is spatially dense but samples only the 78 training angle-frequency
conditions. It is not adaptive residual-based collocation.

### OpenEMS profile benchmark

The FDTD data has nine frequencies from 300 MHz to 1.5 GHz in 150 MHz steps
and nine interior positions from -0.4 m to 0.4 m in 0.1 m steps. The split is
five training frequencies (45 rows), two validation frequencies, and two test
frequencies (18 rows each). All data use a single (45,0) degree p-polarized
incidence case, one geometry, and 50-ohm terminations. At 1.5 GHz, 0.1 m probe
spacing is half a free-space wavelength; the profile data are sparse for
resolving spatial phase and local structure.

The nine probes are useful spatial observations but do not increase the
independent physical test count beyond two held-out frequencies. The
OpenEMS-trained model has 2,916 parameters and only 45 supervised training
rows. The reduced-model network has 14,084 parameters and 2,574 training rows,
but those rows also have strong within-profile and shared-configuration
dependence.

### Normalization and representations

`RadiatedWirePINN` receives 16 dimensionless features. Frequency is a scalar
`f / 1.5 GHz`; angle is represented indirectly through the derived complex
longitudinal source, external-voltage potential, and longitudinal
wave-number ratio. The model also appends `sin/cos(k0 L u)` and
`sin/cos(kx L u)` features. Input feature scales are fixed constants; the
held-out angle values fall within every individual scaled feature's training
minimum/maximum. That rules out simple one-feature range extrapolation, but
not an unseen joint combination in the full feature space.

This phase representation is physically informed and not obviously
incorrect. However, the network has no multi-scale frequency embedding or
explicit guided-line phase feature; it must infer resonant frequency behavior
from the scalar frequency, line-parameter features, and the four spatial
phase features. A smooth `tanh` MLP can exhibit spectral bias, so Fourier or
multi-scale encodings are sensible ablations, not established fixes.

The four real outputs already encode complex scattered voltage and current.
Targets are normalized by `E0*L` for voltage and `E0*L/Zref` for current.
Training minimizes an unweighted mean-square error across the four normalized
channels and sampled rows; evaluation reconstructs total voltage by adding
the external potential. This differs from a per-profile relative complex
error objective and can weight high-amplitude cases differently from the
reported profile metric.

## 2. Saved-checkpoint performance and error slices

Pooled profile metrics in the saved run differ from arithmetic means over
individual profiles. The table below preserves the saved pooled metric;
the per-profile values are shown separately to expose case variation.

| Reduced-model checkpoint | Train pooled mean | Validation pooled mean | Test-frequency pooled mean | Held-out-angle pooled mean |
|---|---:|---:|---:|---:|
| Pretraining, selected by validation (epoch 526) | 0.672 | 0.788 | 0.553 | 0.875 |
| Physics-fine-tuned phase checkpoint | 0.640 | 0.801 | 0.509 | 0.843 |

The linear-interpolation pooled test mean is **0.478**. Physics fine-tuning
lowered validation PDE MSE from 0.003691 to 0.001039 (about 72%), while
validation profile error rose from 0.788 to 0.801. Test-frequency and
held-out-angle profile errors improved to 0.509 and 0.843, respectively.
The changes are not uniform across splits, and the validation-selected
checkpoint remains the pretraining checkpoint. Only one seed is represented.

Across the 24 individual test-frequency profiles, the pretraining checkpoint's
arithmetic mean relative error is 0.772; component-wise linear interpolation
on the identical profiles averages 0.587. The training pooled error is also
substantial (0.672), so the results do not support a simple "memorized
training data" explanation.

| Training angle (degrees) | PINN mean across its 4 test frequencies | Interpolation mean |
|---|---:|---:|
| (15, 0, 45) | 1.121 | 0.578 |
| (30, 90, 90) | 0.593 | 0.457 |
| (60, 0, 90) | 0.959 | 0.989 |
| (75, 90, 45) | 0.539 | 0.451 |
| (30, 0, 135) | 0.972 | 0.609 |
| (60, 90, 45) | 0.449 | 0.436 |

Interpolation is better on five of six training-angle slices; the PINN is
slightly better on one. On the held-out angle, the voltage relative error
exceeds 1 at 19 of 21 frequencies (range 0.717–1.952), while the current
error remains below 1 (range 0.329–0.681). This points to a voltage/source
reconstruction difficulty rather than a uniform failure across all outputs.
It does not identify whether the cause is representation, loss weighting, or
the relative-error denominator.

For the OpenEMS PINN, saved held-out mean profile error is **1.314** versus
**0.945** for interpolation; the PINN voltage/current errors are 1.706/0.921
versus 1.358/0.532. Its validation mean is 1.567. On the same target, the
saved training/validation/test supervised component MSEs are
3.96e-5/4.75e-5/4.13e-5. These absolute MSEs are not directly comparable to
relative profile errors and do not imply good physical accuracy.

## 3. Physics residuals, boundary conditions, and loss balance

The Agrawal residual implementation uses derivatives with respect to normalized
position and normalized line parameters. Left and right terminal conditions
are evaluated on total voltage (scattered voltage plus the incident
potential). Both conditions are imposed by a soft penalty, not by a
hard-constrained output parameterization. Existing unit tests check source
zero limits, origin-phase behavior, finite residuals, and terminal residual
sign conventions. No clear equation/sign defect was found in this inspection;
those tests establish implementation consistency, not physical validity.

Residual distributions below were evaluated on the saved checkpoints at all
profile positions. `row RMS` is the RMS over four real residual channels at
one position.

| Reduced checkpoint | Split | PDE MSE | Row-RMS p95 | Row-RMS max | Boundary MSE |
|---|---|---:|---:|---:|---:|
| Pretraining | Train | 0.003806 | 0.1174 | 0.1991 | 3.01e-5 |
| Pretraining | Validation | 0.003691 | 0.1117 | 0.1923 | 4.93e-5 |
| Pretraining | Held-out angle | 0.005106 | 0.1323 | 0.2293 | 2.48e-5 |
| Physics fine-tuned | Train | 0.001071 | 0.0631 | 0.1490 | 2.24e-5 |
| Physics fine-tuned | Validation | 0.001039 | 0.0597 | 0.1199 | 4.39e-5 |
| Physics fine-tuned | Held-out angle | 0.002230 | 0.0918 | 0.1480 | 2.18e-5 |

The PDE residual improves on every split after fine-tuning, but remains higher
on the unseen angle than on validation. Boundary MSE changes much less; the
validation value remains about 4.4e-5. Residual RMS values are dimensionless
under the implemented normalization and should not be read as field-error
percentages.

The following are fixed-batch gradient probes at saved checkpoints. Loss
weights are `lambda_PDE=0.001` and `lambda_BC=0.1`. Norms are global
parameter-gradient L2 norms after weighting. Values are reproducible for the
script's seed and batch, but a single batch is not a statistical estimate of
the original optimizer trajectory.

| Checkpoint | Weighted loss: data / PDE / BC | Weighted gradient norm: data / PDE / BC | Cosine(data,PDE) | Cosine(data,BC) |
|---|---|---|---:|---:|
| Reduced pretraining | 2.65e-5 / 3.87e-6 / 3.01e-6 | 6.79e-4 / 1.54e-3 / 4.09e-4 | 0.560 | -0.447 |
| Reduced physics fine-tuned | 2.50e-5 / 1.10e-6 / 2.24e-6 | 5.15e-4 / 8.47e-4 / 3.42e-4 | 0.200 | -0.821 |
| OpenEMS saved checkpoint | 3.63e-5 / 1.05e-5 / 9.29e-6 | 3.10e-3 / 5.05e-3 / 2.70e-4 | -0.110 | -0.241 |

The probes show why comparing scalar loss magnitudes alone is insufficient:
the weighted PDE gradient exceeds the data gradient in all three probes, and
the reduced-model data/BC gradients are opposed. This makes adaptive balancing
and progressive refinement worth testing. It does not prove that gradient
conflict caused the validation results; gradients should be sampled over
multiple batches and seeds in the approved experiments.

The OpenEMS history shows a logged data-only validation minimum of 1.605 at
epoch 401 and a physics-fine-tuned minimum of 1.567 at epoch 1026; the
fine-tuning gain is small and still loses to interpolation. The OpenEMS
training script does not retain per-term gradient norms, so the reported
OpenEMS gradient values here are fresh fixed-batch probes of its saved
checkpoint.

## 4. OpenEMS reference reliability and alignment

The profile PINN's target is the `lambda/12`, 40 ns diagnostic. Its metadata
explicitly marks it `not_convergence_certified`; both FDTD runs used
`EndCriteria=0` with a fixed 40 ns limit. The earlier 20.5-to-30 ns response
comparison fails the 5% gate for terminal transfer, profile voltage, and
profile current (10.06%, 13.52%, 5.05%). The 30-to-40 ns and 40-to-50 ns
pairs pass that response-change gate, but the 50 ns simulation endpoint still
does not meet the energy-decay criterion.

At the same 40 ns window, both mesh refinements also fail:

| Mesh pair | Terminal transfer change | Profile voltage change | Profile current change |
|---|---:|---:|---:|
| lambda/10 to lambda/12 | 11.94% | 18.03% | 12.43% |
| lambda/12 to lambda/14 | 19.47% | 18.13% | 10.68% |

The successive mesh changes do not trend toward the 5% threshold. Consequently,
the PINN's OpenEMS scores cannot establish accuracy against converged
electromagnetic truth.

The generator uses a Gaussian-excited plane wave, PML_8 on all boundaries, a
finite 1.2 m by 0.4 m PEC ground plate, a PEC cylindrical wire, and 50-ohm
lumped ports. The analytical line model assumes an infinite PEC plane and a
quasi-TEM wire-over-ground line. The line phase origin was aligned to the
centered FDTD wire, but finite-ground edge effects and the distinction between
a PEC cylinder and the reduced thin-wire line remain model/reference
differences. The reference field is obtained from a no-wire run and the
training parser renormalizes it using an analytic p-polarized field factor;
this normalization has not been independently validated for the finite plate.

Frequency-domain values come from `DFT_time2freq` applied to finite time
records, with the same 40 ns window for reference and loaded runs. The code
does not provide an independent window-length/frequency-extraction validation
for this dataset. Probe data are interior-only and do not directly measure the
terminal boundary residuals. These are additional confounders, not proven
causes of the observed PINN error.

## 5. Evidence-weighted root-cause assessment

| Candidate | Assessment from current evidence |
|---|---|
| Insufficient data coverage | **Strong for OpenEMS angle/geometry generalization:** there is no angle or geometry variation. **Material for reduced-model angle generalization:** six discrete angle cases and one held-out combination. Frequency holdouts are bracketed, so interpolation is a strong baseline. |
| Spectral bias / frequency representation | **Plausible, unisolated.** The `tanh` network uses scalar frequency plus spatial phase features, but no multi-scale embedding. It must learn guided-line resonance structure indirectly. |
| Poor angle representation | **Not a simple marginal-scale failure.** Source-derived features are physically meaningful and held-out marginal feature ranges are inside training ranges; joint angle/source combinations remain sparse. |
| Optimization / loss imbalance | **Plausible and supported by one-batch gradient probes.** Weighted PDE gradient norms exceed data norms and data/BC gradients conflict for reduced checkpoints. Needs multi-batch, multi-seed confirmation. |
| Model capacity | **Unresolved.** The reduced network is large relative to independent configurations, but its training profile error remains high; that is not classic near-zero-train/high-validation overfit. OpenEMS has an especially high parameter-to-row ratio. |
| Incorrect reduced physics formulation | **Not indicated as the main cause of the reduced synthetic benchmark.** The same reduced line model generates its targets, and implementation tests pass. This does not validate the reduced assumptions against real fields. |
| OpenEMS physical/reference mismatch | **A blocking confounder, not a PINN failure diagnosis.** Mesh/time convergence fails and finite/infinite ground assumptions differ. Do not tune the PINN to hide these discrepancies. |
| Complex output representation | **Already explicit as four real channels.** Test phase-aware losses or a different parameterization only as a clearly distinct ablation. |

## 6. Original controlled experiment protocol

The following protocol was presented before the controlled experiments and
later approved. Its results are reported in
[`RADIATED_PINN_GENERALIZATION_RESULTS.md`](RADIATED_PINN_GENERALIZATION_RESULTS.md).

All comparisons should use immutable, grouped splits and report multiple
seeds (at least three if runtime allows). Do not split spatial rows from the
same frequency-angle profile across train and test. Preserve the current model
and outputs as the control.

1. **Baselines first:** control PINN, component-wise linear interpolation,
   cubic interpolation (with a declared edge policy), and a supervised-only
   network. Use identical frequencies, angle/profile groups, target
   normalization, and evaluation points.
2. **Single-factor representation ablations:** (A) Fourier frequency
   features; (B) SIREN; (C) multi-scale spatial/frequency encoding. Evaluate
   parameter-matched and training-budget-matched variants.
3. **Output/loss ablation:** (D) is not “real/imag outputs” because the control
   already has them. Define D as a distinct complex/magnitude-phase-aware
   objective or a formally specified complex-valued layer, while keeping
   output units and baseline data fixed.
4. **Optimization ablations:** (E) compare fixed and gradient-based
   data/PDE/BC balancing while logging loss values, gradient norms, and
   pairwise cosines over multiple batches. (F) compare the current 50/50
   schedule with supervised warm-up and gradual PDE-weight ramping.
5. **Collocation ablation:** (G) compare fixed uniform collocation with
   residual-based adaptive sampling; hold total collocation count constant.
6. **Generalization splits:** separately hold out frequency bands, incidence
   angle configurations, and complete frequency-angle combinations. Add
   excitation configurations only when independently generated data exist.
7. **Metrics:** report complex relative L2, magnitude relative L2, circular
   phase error with a declared low-amplitude mask, per-frequency/per-angle
   metrics, PDE residual distribution, terminal boundary residuals, training
   and inference time, peak memory, and seed variation. Include interpolation
   and supervised controls on exactly the same cases.

The OpenEMS reference must first pass mesh and time/energy checks with
geometry, source normalization, frequency extraction, ports, and probes
aligned to the line model. If the finite-ground configuration is retained,
the comparison model must represent that ground or quantify the finite-ground
effect. Do not begin OpenEMS PINN architecture sweeps until the reference
gate is met.

## Status after controlled execution

Training-only z-score input normalization was the strongest controlled
improvement on the reduced-model benchmark and outperformed linear
interpolation on the four known-angle frequency-test groups. The held-out
angle remains difficult, and the same test split had been reported in earlier
repository diagnostics, so this is not a pristine blinded evaluation.
Fourier frequency and multi-scale encodings did not help; SIREN was mixed;
physics-loss balancing and adaptive collocation showed no consistent
advantage. The OpenEMS reference remains diagnostic because mesh and
time/energy convergence are incomplete. These are not physical-validation
claims, and no shielded-cable PINN or physical-measurement validation is
available.

## Sources

- [`scripts/diagnose_radiated_pinn.py`](../scripts/diagnose_radiated_pinn.py)
- [`scripts/train_radiated_source_pinn.py`](../scripts/train_radiated_source_pinn.py)
- [`scripts/train_openems_radiated_pinn.py`](../scripts/train_openems_radiated_pinn.py)
- [`src/iemi_pinn/radiated_pinn.py`](../src/iemi_pinn/radiated_pinn.py)
- [`docs/FIELD_TO_LINE_COUPLING.md`](FIELD_TO_LINE_COUPLING.md)
- [`docs/VALIDATION_REPORT.md`](VALIDATION_REPORT.md)
- Saved metrics: `outputs/radiated_source_pinn_phase_comparison/` and
  `outputs/openems_radiated_pinn_lambda12_t40_diagnostic/`.
