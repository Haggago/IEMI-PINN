# Forced lossy transmission-line benchmark

## Purpose and scope

This benchmark tests the lossy transmission-line equations and a frequency-
conditioned PINN against an independent SciPy ODE boundary-value solution. It
is a manufactured-source verification case, not a radiated-IEMI validation.
The source is prescribed directly; it is not derived from an incident plane
wave, an OpenEMS field solution, shield current, or transfer impedance.

The phasor convention is \(e^{+j\omega t}\), with current oriented in \(+z\):

\[
\frac{dV}{dz} + (R' + j\omega L')I = s_V(z,\omega), \qquad
\frac{dI}{dz} + (G' + j\omega C')V = 0.
\]

Both ends use 50-\(\Omega\) terminations:
\(V(0)+50I(0)=0\), \(V(L)-50I(L)=0\). The smooth Gaussian source is

\[
s_V = 0.1\exp\left[-\frac{1}{2}
\left(\frac{z/L-0.5}{0.18}\right)^2\right]
\exp\left[j\omega(z-L/2)\frac{0.5}{c}\right]\ {\rm V/m}.
\]

The one-metre coax uses \(\epsilon_r=2.1\), 1-mm inner-conductor radius,
3.345-mm shield inner radius, smooth-copper skin-effect resistance, and an
assumed dielectric loss tangent of \(2\times10^{-4}\). These are benchmark
assumptions, not a measured cable characterization.

## Method

The independent reference integrates the complex first-order line system and
solves for the initial state that satisfies both terminal conditions. The
PINN predicts normalized complex voltage and current from position and
frequency. It uses line-phase/source-phase features and is trained in two
stages:

1. Profile-data pretraining on all 101 spatial samples at each of the 11
   training frequencies.
2. Fine-tuning with the transmission-line residual, endpoint conditions, and
   the same training-frequency profiles.

The three validation and three test frequencies are held out as complete
groups. Validation is used to choose the checkpoint; test metrics are
reported only after that selection. Linear interpolation across the training
frequencies is the baseline and uses the same training profiles.

Reproduce the run from the repository root:

```bash
.venv/bin/python scripts/train_forced_lossy_tl_pinn.py \
  --epochs 500 --collocation-points 1024 --width 64
```

The generated reference profiles are in
[`data/forced_lossy_tl_reference.csv`](../data/forced_lossy_tl_reference.csv).
Machine-readable metrics are in
[`outputs/forced_lossy_tl/forced_lossy_tl_metrics.json`](../outputs/forced_lossy_tl/forced_lossy_tl_metrics.json).

## Results

Complex relative \(L_2\) error across the held-out frequency profiles:

| Split | Method | Voltage | Current |
|---|---|---:|---:|
| Validation | PINN | 0.2452 | 0.1380 |
| Validation | Linear interpolation | **0.2243** | **0.1219** |
| Test | PINN | **0.1904** | **0.1525** |
| Test | Linear interpolation | 0.3035 | 0.2048 |

The validation mean of the voltage/current errors is 0.1916 for the PINN and
0.1731 for interpolation; interpolation is better on validation. On the
three-frequency test split, the corresponding means are 0.1714 and 0.2541,
favoring the PINN. This mixed result is encouraging for the test profiles, but
the small split does not establish robust superiority or generalization to
other cable/source conditions. In particular, do not interpret it as evidence
of improved IEMI prediction.

At the held-out 0.825-GHz example, both the PINN and interpolation track the
ODE reference closely. The PINN reduces the test voltage/current relative
\(L_2\) errors by about 37% and 25%, respectively, compared with interpolation
on this three-frequency aggregate. The held-out PDE residual loss is
\(6.95\times10^{-4}\); this is a scaled training diagnostic, not a profile
accuracy metric.

![Held-out 0.825-GHz profile comparison](../outputs/forced_lossy_tl/forced_lossy_tl_profiles_test.png)

![PINN training losses and validation error](../outputs/forced_lossy_tl/forced_lossy_tl_training.png)

An initial physics-only run was unsuccessful: its test voltage/current errors
were 1.0385 and 0.8853, substantially worse than interpolation. Adding
training-profile supervision and improving the training schedule was necessary
to obtain the current result. The failed-run metrics are recorded here as a
convergence finding; the current output files contain the improved staged run.

## What this establishes—and what it does not

This verifies that the implemented forced lossy-line residual, source
convention, endpoint conditions, reference solver, and profile-training
workflow can produce a useful frequency-held-out surrogate for this
manufactured case. It does **not** validate the distributed source against
electromagnetic fields, cable shielding, external shield currents, bonding,
or the 2019 paper's angle-dependent voltage distributions.

The next required milestone is to derive and independently validate a
physical distributed source from a plane-wave/full-wave or reciprocity model.
The existing OpenEMS coax dataset is port-driven and cannot supply that source
by itself. Do not compare these results to the paper's Monte Carlo CDFs until
the external coupling source, shield transfer impedance, and grounding
conditions are independently validated.
