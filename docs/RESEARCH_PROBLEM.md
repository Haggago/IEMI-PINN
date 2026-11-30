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

The 2019 study is background for the research question: it highlights
wideband radiated coupling, terminal response statistics, and the distinct
mechanisms of unshielded and shielded cables. Its reported setup and numerical
results are **not** replication requirements. Its bandwidth, energy density,
angle laws, and geometries can serve as initial scenarios when they are useful,
but the project may define broader or different conditions with physical
justification.

The manufactured lossy-line and ideal port-driven coax experiments are
implementation checks, not evidence that the desired radiated-IEMI PINN
already works. The research should validate the selected governing model
against analytical limits and independently converged numerical references.
It should compare PINN and non-neural baselines on the same physical
definitions, including excitation, terminations, grounding, and response
window. Do not compare normalized profile errors directly with dimensional
terminal-voltage statistics.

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

## Research acceptance criteria

1. **Define the physical scope.** State cable geometries, ground/reference
   conductor, source spectrum and polarization, line materials, load and
   shield-ground impedances, uncertainty distributions, and the worst-case
   response objective. Use the reference paper to inform choices, not dictate
   them.
2. **Derive the coupling model.** Specify the field-to-line or Maxwell
   equations, source units and phasor convention, boundary/initial conditions,
   and shield coupling. Keep unmeasured quantities—especially braid transfer
   impedance and exterior shield current—explicitly unknown until sourced.
3. **Verify the conventional reference.** Check zero excitation, dimensional
   consistency, terminal conditions, limiting analytical cases, and
   independent solution methods. For any full-wave reference, demonstrate
   mesh/time convergence; the current proposed gate is at most 5% change in
   terminal response and profiles between final refinements.
4. **Evaluate the PINN on held-out physical cases.** Include governing
   equation residuals, source/terminal conditions, complex profile and
   terminal-waveform errors, and a declared conventional solver and
   interpolation baseline. Hold out complete frequency, angle, geometry,
   load, and grounding groups as appropriate.
5. **Test the research contribution.** Compare worst-case peak estimates,
   sensitivity, generalization, physical consistency, training/inference
   cost, and uncertainty. Use independent solver runs to verify optimized
   high-response cases and Monte Carlo or another declared statistical method
   to check CDF estimates.
6. **Keep evidence classes distinct.** Synthetic data can test code paths;
   manufactured-source and port-driven cases can test line/PINN solvers;
   only a validated radiated-field source and matched physical references can
   support radiated-IEMI conclusions.

These are project criteria, not thresholds claimed by the reference paper.
Numerical agreement with the paper's reported tables or CDFs is not an
acceptance requirement.
