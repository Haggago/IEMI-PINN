# Radiated PINN data analysis

## Scope and method

This analysis summarizes existing outputs; it does not retrain either model or
generate new electromagnetic data. Complex relative $L_2$ errors are compared
for the reduced-model PINN and the OpenEMS-supervised diagnostic PINN. OpenEMS
held-out predictions are grouped by frequency before error calculation.
Spatial probes within a profile are treated as correlated observations, not
independent replicates.

## Data-quality checks

- Held-out prediction rows: 18; unique held-out frequencies:
  2; spatial nodes per frequency:
  9.
- Missing numeric values: 0;
  duplicate frequency-position keys: 0.
- The two held-out groups are 750 MHz and
  1350 MHz.

## Accuracy results

For the reduced transmission-line reference, the held-out-frequency mean
profile error is 0.553
for the PINN and
0.478
for linear interpolation. On the held-out angle case, the PINN mean error is
0.875; no paired baseline
for that case is recorded.

For the OpenEMS diagnostic, aggregate held-out mean profile error is
1.314 for the PINN
and 0.945
for interpolation. The OpenEMS reference is marked
`not_convergence_certified`.

| Held-out frequency | Nodes | PINN voltage | Interpolated voltage | PINN current | Interpolated current | Mean-error increase |
|---:|---:|---:|---:|---:|---:|---:|
| 750 MHz | 9 | 0.879 | 0.722 | 0.910 | 0.495 | 47.1% |
| 1350 MHz | 9 | 0.975 | 0.754 | 0.929 | 0.555 | 45.4% |

![Aggregate held-out accuracy](accuracy_comparison.png)

![Errors by frequency group](openems_frequency_group_errors.png)

## Descriptive paired statistics

There are only 2 held-out
frequency groups. Across these groups, the unweighted mean paired difference
in the arithmetic mean of voltage/current relative errors
(`PINN - interpolation`) is
0.292; the sample standard
deviation is 0.007.
The paired differences are
0.287, 0.297.
This is descriptive only. No p-value or confidence interval is reported:
with two groups, inferential estimates would be unstable, and spatial nodes
must not be treated as independent samples to inflate the sample size.

## Numerical stability context

9 of 15 recorded time-window/mesh metric comparisons
fail their stored 5% threshold. In particular, both mesh refinements fail;
these targets are not a converged physical reference.

![Time and mesh response changes](reference_convergence.png)

## Interpretation

Both recorded PINN evaluations are worse than linear interpolation on their
respective held-out-frequency tests. The OpenEMS-supervised result is
diagnostic, not physical validation: its reference is mesh-dependent and
covers only one angle and geometry. These data do not establish statistical
significance, robust generalization, or shielded-cable performance.
