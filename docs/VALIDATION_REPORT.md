# Validation report

## Verdict

**The repository does not yet validate the proposed radiated-IEMI PINN
research approach.** The 2019 paper is context, not a reproduction target. The
tests establish useful implementation consistency, but the PINN has not yet
been validated for radiated cable coupling against independent physical
references.

## Checks completed

### Software and deterministic line reference

The full test suite passes: **34 passed** with the project Python environment.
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
independent unshielded-wire benchmark: a 1 m wire, 1 cm high, 1 mm radius, 50-ohm terminations,
\(\theta=45^\circ\), \(\phi=0^\circ\), p polarization. The OpenEMS response is
renormalized to the incident-field amplitude at the ground-plane origin. The
input data and exact invocation are:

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
| Lossless line | 1.5840 | 0.4653 | 112.28 degrees | 11.72% |
| Copper-loss line | 1.5833 | 0.4645 | 112.31 degrees | 11.83% |

Both candidates fail the project's 10% peak and complex relative \(L_2\)
thresholds. These are internal research acceptance criteria, not thresholds
from the paper. The plot is
[`../outputs/radiated_iemi/openems_agrawal_comparison.png`](../outputs/radiated_iemi/openems_agrawal_comparison.png);
machine-readable metrics are in
[`../outputs/radiated_iemi/openems_agrawal_comparison.json`](../outputs/radiated_iemi/openems_agrawal_comparison.json).

This is a **single-setup comparison**, not a convergence study. The OpenEMS
geometry is a finite PEC plate and a rectangular PEC conductor, while the
reduced model assumes an infinite PEC plane and an idealized thin circular
wire. The discrepancy cannot yet be attributed uniquely to the line equations,
source normalization, finite geometry, mesh, or time-window effects. No PINN
claim should be made from this comparison.

A subsequent cylinder/lambda-10 refinement attempt used the existing
energy-decay stop criterion. At about 81,600 time steps, the solver energy was
still approximately 14 dB below its peak, and had risen from an earlier
minimum near 16.6 dB below peak. The run did not reach the requested 40 dB
decay threshold and was stopped before it could yield an accepted dataset.
Therefore **no mesh/time convergence result is available**. The attempt shows
that this OpenEMS configuration's automatic decay criterion may not terminate
in a practical time; future comparisons need bounded observation windows,
paired reference/loaded windows, and explicit duration-refinement checks.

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
- Retained the OpenEMS source CSV in the repository and regenerated the JSON
  metrics with the current comparison script.

The synthetic coupling-length function remains a workflow surrogate; its
voltage values cannot support physical cable-response conclusions. Agreement
with the paper's CDFs is neither available nor required.

## Research acceptance requirements

1. Complete and verify physically justified source models for the unshielded
   and shielded cable cases. For the shielded branch, obtain traceable shield
   transfer impedance, exterior shield current, and grounding definitions.
2. Resolve the current OpenEMS comparison discrepancy with consistent
   geometry, source normalization, phase convention, and terminal definitions;
   then demonstrate numerical convergence of the independent reference.
3. Train a source-conditioned PINN against that validated reference, enforcing
   the governing PDE and physical boundary/source conditions.
4. Evaluate complete held-out physical configurations against both the
   conventional solver and a non-neural baseline; report profile, waveform,
   peak-response, physical-residual, generalization, and compute-cost metrics.
5. Use the validated PINN/reference pair to study worst-case response,
   sensitivity, and uncertainty for declared input distributions. The
   background paper's exact distributions and CDF values are optional
   comparisons, not success criteria.
