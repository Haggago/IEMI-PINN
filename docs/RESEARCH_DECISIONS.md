# Research decision log

This log records auditable decisions and their evidence. It does not contain
private chain-of-thought. Status is one of **proposed**, **implemented**,
**validated for the stated scope**, or **rejected**.

## D-01 — Preserve baselines as separate evidence classes

**Research question:** Can existing synthetic, port-driven, and forced-line
experiments be treated as one IEMI validation set?

**Alternatives:** combine metrics under one model label; or retain distinct
labels and references.

**Decision:** Keep three evidence classes separate: synthetic workflow,
port-driven ideal-coax OpenEMS, and manufactured-source lossy-line BVP.

**Evidence/justification:** They use different excitation, geometry, and
reference data. Their scores do not estimate the same physical quantity.

**Limitations:** None of these classes validates radiated shielded-coax
coupling.

**Status:** Implemented; separation is documented in the
[repository audit](REPOSITORY_AUDIT.md).

## D-02 — Use the manufactured lossy-line experiment only as a software gate

**Research question:** Does the forced lossy-line implementation and profile
PINN run against an independent numerical solution?

**Alternatives:** accept a low PDE residual as validation; or compare full
profiles and endpoints with an independent ODE solution and interpolation.

**Decision:** Use the SciPy ODE reference, complex profile errors, complete
frequency holdouts, endpoint checks, and interpolation baseline.

**Evidence/justification:** The PINN test errors are 0.1904/0.1525 for
voltage/current; validation is mixed, with interpolation slightly better.
The source is manufactured, so this is not physical coupling validation.

**Status:** Validated for the stated manufactured case only. See
[`FORCED_LOSSY_TL_BENCHMARK.md`](FORCED_LOSSY_TL_BENCHMARK.md).

## D-03 — Do not select a field-to-line formulation by convenience

**Research question:** Which source formulation yields correct distributed
excitation for the target cable and field?

**Candidates:** Taylor's terminated two-wire treatment; Agrawal's
multiconductor scattered-voltage formulation; Rachidi's magnetic-excitation
formulation. The formulations use different field/voltage representations;
their sources cannot be combined term-by-term without deriving the
transformation and reference conditions.

**Evaluation:** Derive each form for the chosen geometry, check signs/units and
boundary conditions, establish equivalence in an appropriate limiting case,
then select the least ambiguous form for the reference solver.

**Decision:** Select Agrawal scattered-voltage equations for the first
reduced-order unshielded wire-over-PEC case. Retain the 2019 reciprocity/FIT
method as useful background and Rachidi's magnetic-source formulation as a
cross-check. The selected model is evaluated against its governing equations
and independent numerical references; reproducing the paper's model or results
is not required. Leave shielded coax blocked until frequency-dependent braid
transfer impedance and external shield current are available from traceable
sources or validated calculations.

**Status:** Selected for Stage 3 implementation; not yet numerically validated.
Derivation and assumptions are in
[`FIELD_TO_LINE_COUPLING.md`](FIELD_TO_LINE_COUPLING.md) and
[`PHYSICAL_MODEL.md`](PHYSICAL_MODEL.md).

## D-04 — Separate roles of Monte Carlo, LHS, PCE, BO, and Sobol methods

**Decision:** Retain Monte Carlo as an independent statistical reference;
use LHS for space-filling design; evaluate adaptive PCE as a distribution
surrogate; use Bayesian optimization for an objective's high-response
configuration; use Sobol indices for variance attribution under declared
input distributions. Consider interval/robust analysis if those distributions
are not defensible.

**Justification:** These techniques answer different questions and are not
interchangeable. LHS is a design, BO is an optimizer, and neither alone
produces a validated probability distribution or a guaranteed global bound.

**Status:** Proposed. No physical UQ method has yet been evaluated on validated
field-to-line responses.

## D-05 — Prefer a staged reduced-order model before a 3-D Maxwell PINN

**Alternatives:** full 3-D Maxwell PINN; externally forced lossy TL PINN;
conventional TL solve with a reduced-order electromagnetic source.

**Decision:** Prioritize a physically grounded source derivation and a
conventional TL reference; evaluate a source-conditioned TL PINN only after
the source passes that reference. Keep full Maxwell PINNs as an alternative
formulation to assess if computationally justified.

**Justification:** A reduced physical model isolates whether a PINN adds value
without conflating source-model errors with neural approximation errors. A
full-wave reference remains essential for validating the coupling source.

**Status:** Proposed; consistent with the staged plan in
[`RESEARCH_ASSESSMENT.md`](RESEARCH_ASSESSMENT.md).

## D-06 — No novelty or superiority claim at this stage

**Evidence:** The current PINN results concern ideal port-driven or
manufactured-source lines. Neither tests wideband radiated excitation, braid
transfer impedance, shield currents, a grounding ensemble, or worst-case
voltage distributions.

**Decision:** Report the current work as preliminary solver/PINN pipeline
verification. Assess scientific contribution only after literature comparison,
physical validation, and fair numerical baselines. Do not use agreement with a
single paper as a substitute for these checks.

**Status:** Active constraint.
