# Research problem and testable hypotheses

## Research question

Can a physically derived radiated-field-to-cable model, coupled to a
source-conditioned PINN, predict terminal voltage/current responses and
statistical worst cases for shielded and unshielded cables with accuracy
comparable to independent electromagnetic/line solvers, while reducing the
number or cost of expensive forward evaluations?

This is a research question, not a result. The current code does not yet
represent that complete physical pipeline.

## System and variables

The physical system is a cable above a ground reference, illuminated by a
wideband electromagnetic field. The model must distinguish:

1. **Excitation:** complex or time-domain incident field, spectrum, energy
   normalization, incidence, azimuth, polarization, and cable orientation.
2. **Cable:** length, height, geometry, material parameters, per-unit-length
   \(R',L',G',C'\), and for a shielded line, shield construction and
   frequency-dependent transfer impedance.
3. **Terminations:** center-conductor/load impedances and independent shield
   grounding impedances.
4. **Outputs:** complex spatial voltage/current, terminal waveforms, peak
   terminal voltage over a declared time window, and its distribution across
   uncertain configurations.

The present manufactured benchmark is kept separate: it fixes a smooth source,
assumed line parameters, and 50-ohm Robin endpoints. It does not sample the
physical angle, cable, or shield variables above.

## Competing hypotheses

- **H1—physics/data PINN:** A conditional lossy-line PINN trained on
  independently validated distributed sources and profiles can generalize to
  complete held-out frequency/configuration groups better than simple
  interpolation without violating physical boundary conditions.
- **H2—direct conventional solve:** Given a valid reduced-order coupling
  source, a conventional TL solver may be sufficiently fast and accurate that
  a PINN offers no practical benefit. This is a required baseline, not a
  strawman.
- **H3—surrogate-assisted UQ:** Adaptive PCE built on a validated forward
  model may estimate moments and CDF quantiles with fewer forward evaluations
  than brute-force Monte Carlo, subject to independent Monte Carlo checks.
- **H4—targeted optimization:** Bayesian optimization may find high-response
  configurations with fewer solver calls than random/LHS search, but does not
  guarantee a global maximum.

Each hypothesis is falsified if it fails predeclared accuracy, convergence, or
cost criteria on data not used for fitting or method selection.

## Scope and evidence boundary

The original study evaluates worst-case terminal voltage under a
300 MHz–1.5 GHz, 1 mJ/m² excitation and random angles/polarization; it uses
reciprocity-based coupling and a TL/MoM model for shielded coax. The present
repository has not reproduced those physical assumptions or CDFs. The
manufactured lossy-line and ideal port-driven coax experiments remain
separate implementation checks.

Do not compare profile relative errors directly with dimensional terminal
voltage statistics. Statistical results must use the same physical model,
input distributions, grounding/termination conditions, and voltage definition
before comparing CDFs.

## Candidate contributions to evaluate

1. A rigorously derived field-to-line source for radiated cable coupling.
2. A source-conditioned PINN for the lossy line response, validated against
   full-wave and conventional TL references.
3. Adaptive PCE for voltage distributions, checked against independent
   Monte Carlo.
4. Bayesian search for high-response configurations, verified by independent
   solves and compared with random/LHS search.
5. Sobol sensitivity results under explicitly stated probability
   distributions.

The possible contribution is the validated integration and comparison of
these elements—not presumed novelty of PINNs, PCE, BO, or Sobol analysis alone.

## Next milestone acceptance criteria

**Stage 2: physical field-to-line formulation**

- Compare Taylor, Agrawal, and Rachidi formulations from primary sources.
- Define variables, reference potentials, conductor/current directions,
  source units, phasor/time convention, terminal conditions, and shield
  coupling for the selected geometry.
- Show dimensional consistency and the transformation/equivalence conditions
  when comparing alternative formulations.
- Verify zero excitation gives zero response and verify a tractable analytical
  line case before integrating a PINN.
- Keep any unverified parameter (especially braid transfer impedance)
  explicitly labeled; do not silently infer it from an ideal coax.

**Stage 3: independent reference**

- Compare the reduced line solver with an analytical solution in a limiting
  case.
- For any OpenEMS-derived reference, demonstrate mesh and time refinement;
  proposed gate: terminal response and spatial profiles change by at most 5%
  between the final two refinements over the reported band.
- Validate the recovered distributed source independently of the PINN.

The 5% convergence criterion is a proposed project gate, not a claim about the
current pilot or a standard imposed by the paper.
