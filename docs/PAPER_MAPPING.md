# Paper-to-repository mapping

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

The repository cites equations (2)-(7) of the original text by their
corresponding implementation in `physics.py` and `transmission_line.py`.

## Explicit implementation assumptions

The `coupling_length()` function is a synthetic, transparent surrogate.  It is
not the FIT or TL/MoM coupling length published in the paper.  It is designed
to test PINN and sensitivity workflows without misrepresenting unavailable
numerical field solutions.

The PINN telegrapher loss is a lossless normalized approximation.  It does not
model braided-shield transfer impedance or 3D radiation patterns.  Those
effects require a paper-faithful independent solver and/or original data.

## New contribution

The PINN predicts parameterized complex voltage/current fields and uses
telegrapher residuals as physics loss.  The parameter sweep and CDF pipeline
extend the paper's output to reproducible training/evaluation experiments.
