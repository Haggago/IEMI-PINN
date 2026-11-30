# Background-paper mapping

The cited paper is used to motivate the radiated-cable coupling problem and
identify relevant physical quantities. Its solver, exact parameter study, and
reported numerical values are not targets that the PINN project must reproduce.
The entries below are contextual facts, not mandatory experiment settings.

## Sourced facts

The supplied 2019 IEEE Transactions on Electromagnetic Compatibility article
provides the following details:

- Victim structures: an equivalent unshielded common-mode wire above ground,
  an unshielded differential line, and an RG-58-type coaxial cable.
- Excitation: 300 MHz to 1.5 GHz and energy density 1 mJ/m^2.
- Random variables: theta in [0, 90] degrees, phi and eta in [0, 360] degrees,
  each sampled uniformly and independently.
- Full-wave FIT was used for the unshielded case; combined TL/MoM was used for
  the differential and coaxial configurations.
- The original paper used 10^5 Monte Carlo angle samples and 1-degree angular
  resolution.
- The paper reports length as comparatively weak, while terminal/load
  impedances and height matter strongly for unshielded structures.  Grounding
  strategies dominate coaxial cable shielding behavior.

The energy-normalized worst-case spectrum and voltage expression (paper
equations (4)-(5), using a one-sided positive-frequency convention) are
implemented in `physics.py` as one candidate objective. The reciprocity-derived
coupling-length equation (3) is not implemented: `coupling_length()` is a
synthetic workflow surrogate. Developing and validating a physically grounded
source-conditioned PINN is the research objective; matching the paper's
solver outputs is not required.

## Explicit implementation assumptions

The `coupling_length()` function is a synthetic, transparent surrogate.  It is
not the FIT or TL/MoM coupling length published in the paper.  It is designed
to test PINN and sensitivity workflows without misrepresenting unavailable
numerical field solutions.

The PINN telegrapher loss is a lossless normalized approximation. It does not
model braided-shield transfer impedance or 3D radiation patterns. Those
effects require physically justified models and independent validation, using
traceable measurements or suitable numerical references.

## New contribution

The PINN predicts parameterized complex voltage/current fields and uses
telegrapher residuals as physics loss. The research contribution to evaluate is
whether a source-conditioned PINN, coupled to validated radiated-field models,
can accurately predict cable responses and support worst-case analysis.
Parameter sweeps and statistical workflows are tools for that evaluation, not
claims of improvement over the paper.
