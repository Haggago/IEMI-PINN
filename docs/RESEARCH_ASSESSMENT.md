# Research assessment: PINNs for radiated-IEMI cable coupling

## Executive assessment

The repository is a useful prototype, but it does not yet implement a
validated radiated-IEMI PINN for the research objective. It currently contains
(1) a transparent synthetic reciprocity-inspired coupling model, (2) a generic
lossless telegrapher PINN trained partly on constructed targets, and (3) a
separate OpenEMS port-driven ideal-coax profile experiment. The coax experiment
is a valuable solver/PINN baseline, but it is not an external-field coupling
or shield-grounding validation.

The recommended first research model is an **externally forced, lossy
transmission-line PINN**, with its distributed source derived independently
from a full-wave, reciprocity, or another validated coupling model. This
directly addresses the research objective while keeping the central physics
tractable. Do not make a full 3D Maxwell PINN the first end-to-end
implementation by default; assess it as an alternative if the reduced source
model proves inadequate. Use Maxwell PINNs as local benchmarks for interface
and absorbing-boundary methods where useful.

No novelty or superiority claim is justified yet. First demonstrate
convergence against an independent solver and generalization to held-out
frequencies, angles, geometries, loads, and grounding configurations.

## Literature review

The summaries below distinguish what was reported from how it transfers to
this project. DOI and arXiv links identify the cited works. Most details are
from their abstracts; where full text was accessible, that is noted. The
FE-PIRBN full text/abstract was not accessible during this review, so no
results are inferred from its title.

1. **“A Physics-Informed Neural Network Framework for Lossy Telegrapher
   Equations with a Formulated Multi-Physics Environmental Extension”** —
   [Computation 14(9), 208 (2026)](https://doi.org/10.3390/computation14090208).
   This is the closest methodological match: a lossy telegrapher PINN is compared
   with an FDTD reference, and sparse terminal data are used for inverse
   parameter recovery. The abstract reports strong recovery of \(L'\) and
   \(C'\), but weak identifiability of \(R'\) and \(G'\), supported by a
   Fisher-information analysis. Its IEEE 738 thermal balance, sag-tension,
   and dynamic-line-rating terms are explicitly zero-weighted in the
   reported benchmarks. Those multi-physics extensions are therefore
   formulations, not empirically validated features in that study. **Use:**
   lossy line residuals, identifiability diagnostics, and separation of
   forward and inverse problems. **Limit:** it does not provide a radiated
   IEMI source or shield-grounding model.

2. **“PINNs for Solving Unsteady Maxwell’s Equations: Convergence Issues and
   Comparative Assessment with Compact Schemes”** — Shaviner et al.,
   *Neural Computing and Applications* 37 (2025), [arXiv:2504.12144
   (full text)](https://arxiv.org/abs/2504.12144),
   [journal DOI](https://doi.org/10.1007/s00521-025-11554-2). The work
   compares PINNs with FDTD and a compact Padé scheme on 1D and 2D wave
   cases, and ablates Fourier features, periodic boundary enforcement, and
   temporal-causality training. Its NTK analysis reports uneven spatial
   learning: convergence rate correlates with temporal error more clearly
   than spatial error. **Use:** a warning that low aggregate loss is not
   enough; report spatially resolved error and solver/runtime comparisons.
   **Limit:** canonical wave domains are not cables, external forcing, or
   terminal coupling.

3. **“A Physics-Informed Neural Networks for Solving 2D Frequency-Domain
   Electromagnetic Waves in the Differential Form of Maxwell’s Equations”** —
   Tufa et al., *Advances in Mathematical Physics* (2026),
   [DOI](https://doi.org/10.1155/admp/5520631). The abstract describes a
   Helmholtz reformulation with real/imaginary field components and
   rectangular, circular, annular, and eccentric-circular domains, compared
   with finite differences. It reports improvements from residual-based
   sampling and attention variants, with MSE values on the order of
   \(10^{-7}\)--\(10^{-8}\). **Use:** geometric flexibility and complex
   frequency-domain outputs are relevant design references. **Limit:**
   these are 2D Maxwell benchmarks, not radiated cable-coupling data; the
   reported abstract-level comparisons do not establish performance on
   3D shield structures or external IEMI sources.

4. **“A Domain-Adaptive Physics-Informed Neural Network for Inverse Problems
   of Maxwell’s Equations in Heterogeneous Media”** — Piao et al., *IEEE
   Antennas and Wireless Propagation Letters* 23(10) (2024),
   [DOI](https://doi.org/10.1109/LAWP.2024.3413851). The abstract proposes
   decomposing heterogeneous media into homogeneous subdomains, putting
   interface conditions into the loss, and adapting the subdomain
   decomposition during training; two case studies are reported.
   **Use:** a possible strategy if material interfaces prevent convergence.
   **Limit:** this is an inverse heterogeneous-Maxwell approach and is not
   evidence that domain adaptation is needed for the present coax TL model.

5. **“Approximating Electromagnetic Fields in Discontinuous Media Using a
   Single Physics-Informed Neural Network”** — Nohra and Dufour,
   [arXiv:2407.20833 (full text)](https://arxiv.org/abs/2407.20833).
   The method uses first-order Maxwell equations, a smoothed level-set
   representation, interface-localized features and normals as network
   inputs, and strong initial/boundary constraints. It compares 3D
   parametric static and transient examples with FEM and studies
   single/multiple interfaces. The paper reports better behavior than
   global Fourier features in its interface tests. **Use:** useful if
   dielectric/conductivity discontinuities must be represented explicitly.
   **Limit:** its examples are nondimensionalized material-interface
   problems, not lossy conductors, shield transfer impedance, or a radiated
   IEMI cable.

6. **“Physics-Informed Neural Networks for the Time-Domain Maxwell Equations
   with Split-Field Perfectly Matched Layers”** — Liu et al.,
   [arXiv:2606.25323 (2026 preprint)](https://arxiv.org/abs/2606.25323).
   This conference-submission preprint embeds split-field PML equations in
   the same residual framework as the physical domain, with initial,
   boundary, and optional measurement losses; it uses Adam followed by
   L-BFGS. It reports 1D and 2D Gaussian-pulse comparisons with analytical
   and FDTD references. **Use:** a practical reference if a Maxwell PINN
   needs an open-domain boundary. **Limit:** its examples are simple pulse
   problems, and some comparisons avoid PML altogether; it is not
   validation of a cable/PML geometry or the coax dataset in this repo.

7. **“FE-PIRBN: Feature-Enhanced Physics-Informed Radial Basis Neural
   Networks for Solving High-Frequency Electromagnetic Scattering Problems”**
   — Zhang et al., *Journal of Computational Physics* 527 (2025),
   [DOI](https://doi.org/10.1016/j.jcp.2025.113798). The bibliographic
   record verifies the topic and title, but the article abstract/full text
   was not available to inspect here. **Use:** treat it as a lead for
   high-frequency scattering architectures, not as evidence for a specific
   implementation or claimed performance until the paper is obtained and
   reviewed.

8. **“Fast Electromagnetic Field Simulation Using a Current-Density-Based
   Physics-Informed Neural Network”** — Gao et al.,
   *Scientific Reports* 16, 3168 (2026),
   [DOI/full-text record](https://doi.org/10.1038/s41598-025-33166-5).
   The full text describes a current-density-conditioned model for
   Poisson-based potential/field prediction, trained with data, PDE, and
   field losses and compared with finite differences. Its reported
   workloads include laser-target and field-circuit scenarios; the
   reported speed comparison does not represent a full-wave Maxwell solve
   and should not be read as a PINN speedup over OpenEMS. **Use:** source
   parameters should be inputs when multiple excitations are intended.
   **Limit:** Poisson electrostatics/quasi-static source-field prediction is
   not broadband wave propagation or a shielded-cable coupling solution.

9. **“Advancements in Physics-Informed Neural Networks for Solving Maxwell’s
   Equations: A Systematic Literature Review”** — Schmeing and Pioch,
   *Electronics* 15(11), 2424 (2026),
   [DOI](https://doi.org/10.3390/electronics15112424). The review reports
   screening 139 eligible publications from 500 records (2020--2025);
   2D problems, feed-forward architectures, and physics-only training
   dominate its sample. It proposes a reproducibility/reporting checklist.
   **Use:** a useful checklist and evidence that methodological diversity
   and labeled-data validation remain gaps. **Limit:** a literature review
   is not a cable solver benchmark, and its conclusions depend on its search
   and screening protocol.

### Implications for this project

The literature supports using PINNs to approximate Maxwell or telegrapher
solutions, but none of the reviewed evidence establishes an end-to-end,
validated PINN for radiated-IEMI cable coupling. The telegrapher study is most
directly applicable to the field solver; the interface/PML studies are useful
technique references. The 2019 paper is one background reference for mapping
incident fields to cable responses and studying uncertainty in angle and
polarization; its specific method and results are not project acceptance
targets.

## Repository assessment

### What is implemented

- [`src/iemi_pinn/physics.py`](../src/iemi_pinn/physics.py) explicitly labels
  `coupling_length()` as a synthetic, reciprocity-inspired surrogate. It is
  not the original paper's FIT or TL/MoM coupling transfer function.
- [`src/iemi_pinn/data.py`](../src/iemi_pinn/data.py) samples the angle
  variables and builds Monte Carlo summaries from that surrogate. The
  default experiment uses 1,000 samples, not the paper's 100,000.
- [`src/iemi_pinn/transmission_line.py`](../src/iemi_pinn/transmission_line.py)
  implements a lossless complex telegrapher residual with a voltage-source
  term. It does not include \(R'\), \(G'\), shield transfer impedance, or
  end-grounding dynamics.
- [`src/iemi_pinn/model.py`](../src/iemi_pinn/model.py) and
  [`src/iemi_pinn/losses.py`](../src/iemi_pinn/losses.py) implement a
  generic PINN, but not a coax-specific lossy or externally forced model.
- [`src/iemi_pinn/training.py`](../src/iemi_pinn/training.py) draws random
  collocation inputs and constructs analytic target values from those same
  inputs. These are manufactured targets for workflow training, not
  measured or solver-derived cable fields; the training path does not
  provide explicit physical terminal boundary data.
- The OpenEMS wire dataset is a single-wire benchmark, not a braided coax
  or shield-grounding simulation. Optional axial voltage/current probes have
  been added to the plane-wave run. A 15-ns coarse pilot produced finite
  profiles but ended only about 15 dB below peak energy, so these profiles are
  extraction-pipeline evidence, not convergence-certified validation data.
- The OpenEMS coax PINN uses spatial profiles from a port-driven, ideal
  PEC/PTFE coax with PML-absorbed axial boundaries. Its frequency-held-out
  result tests interpolation for that modeled line. It has no external
  radiated-field source or physical shield-bond/grounding model.

### What the coax result establishes

The committed coax profile experiment reports withheld-frequency relative
\(L_2\) errors of 3.32% for voltage and 3.88% for current, compared with
42.84% and 42.86% for linear-frequency interpolation. Reconstructed \(S_{21}\)
relative \(L_2\) error is 3.06% versus 62.67% for interpolation. For \(S_{11}\),
the PINN's absolute RMSE (0.0177) is worse than interpolation (0.00383).
Reconstructing the port S-parameters from the OpenEMS profiles agrees with
the port sweep to about \(6.2\times10^{-5}\) complex RMSE.

These are useful, measurable validation results for the profile extraction,
wave orientation, and frequency interpolation task. They do not validate
radiated cable coupling: the background paper evaluates worst-case terminal
voltages under radiated excitation and varies plane-wave angles, polarization,
and coax grounding. Its coax model uses a TL for the interior, shield transfer
impedance to form distributed voltage sources, and MoM for exterior shield
currents and radiation. The current OpenEMS coax case is port-fed and lacks
those coupling mechanisms.

### Manufactured forced-lossy-line benchmark

The repository now includes a SciPy ODE reference and source-aware
physics/data PINN for a manufactured distributed voltage source on a lossy
coax transmission line. The line convention, endpoint impedances, training
schedule, held-out frequency splits, results, figures, and scientific limits
are recorded in
[`docs/FORCED_LOSSY_TL_BENCHMARK.md`](FORCED_LOSSY_TL_BENCHMARK.md).
On three held-out test frequencies, the PINN's voltage/current complex
relative \(L_2\) errors are 0.1904/0.1525, versus 0.3035/0.2048 for linear
interpolation. On validation frequencies, interpolation performs slightly
better overall. This is an equation/model-pipeline verification only: its
Gaussian source is manufactured and is not an OpenEMS- or plane-wave-derived
IEMI coupling source. It therefore does not complete the independent
full-wave-versus-reduced-line validation in the staged plan.

## Formulation and architecture choice

### Candidate line model

For a single-mode cable, a general frequency-domain forced lossy-line form is

\[
\frac{\partial V}{\partial z}+(R'+j\omega L')I=s_V(z,\omega),\qquad
\frac{\partial I}{\partial z}+(G'+j\omega C')V=s_I(z,\omega),
\]

where \(R',L',G',C'\) are per-unit-length parameters and \(s_V,s_I\) are
equivalent distributed sources. The source definitions and signs depend on
the selected field-to-line coupling convention; they must be derived and
unit-tested for the chosen convention rather than inferred from the
lossless, port-fed coax case. Boundary conditions must encode the actual
terminal impedances and shield bonds, with one consistent current orientation.
For a shielded cable, the source model must account for induced external
shield current and transfer impedance (or an equivalent validated
field-to-line coupling formulation).

### Architecture comparison

| Candidate | Strength | Main risk | Recommendation |
|---|---|---|---|
| Full Maxwell PINN | Direct field solution; can represent interfaces and radiation/PML | 3D geometry, high-frequency convergence, and source/mesh burden; difficult to validate as a first step | Use first for small canonical interface/PML benchmarks, not the initial end-to-end cable model |
| Externally forced lossy TL PINN | Directly predicts cable \(V/I\), terminal response, and grounding effects; aligns with the original TL/MoM reduction | Accuracy depends on an independently correct distributed source and line parameters | **Primary staged approach** |
| Coupled Maxwell--TL model | Captures feedback between exterior fields and cable currents | Largest implementation and validation burden; risks duplicating a solver without a clearly defined PINN advantage | Defer unless source-only reduction demonstrably fails |
| Reciprocity/reduced-order source plus TL solver/PINN | Closest to the 2019 paper; efficient angle/frequency Monte Carlo once transfer data are available | Requires valid radiation/transfer data, including shield bonds and transfer impedance | Use as the physics/data pipeline feeding the forced line model |

## Staged research plan

1. **Freeze the evidence boundary.** Preserve the synthetic dataset and
   existing coax PINN as separately named baselines. Do not mix their scores
   with external-coupling results.
2. **Specify the source and boundary model.** A consistent phasor/current
   convention and manufactured source/50-\(\Omega\) endpoint case are now
   documented for the lossy-line equation benchmark. The physical
   field-to-line source, shield-current signs, transfer impedance, and
   grounding conditions remain to be derived and validated.
3. **Create an independent solver benchmark.** The manufactured lossy-line
   case now has an independent SciPy ODE reference. Optional OpenEMS axial
   probes now record \(V/I\) for the plane-wave-driven unshielded wire with
   the same 50-\(\Omega\) endpoint conditions as its terminal spectra; the
   first coarse pilot is not converged. Generate converged profiles and
   equivalent sources before adding a shielded case with explicit
   bonds/transfer impedance. Demonstrate mesh/time convergence before
   treating FDTD data as reference truth.
4. **Validate the conventional reduced line model.** Compare its profiles
   and terminal quantities against the full-wave solution before fitting a
   PINN. A PINN cannot repair a wrong coupling source.
5. **Train a source-aware, lossy TL PINN.** Enforce the governing residual
   and physical boundary conditions; use solver data as an explicit
   supervised term where available. Compare against the conventional TL
   solver, analytic special cases, and interpolation baselines.
6. **Test generalization without leakage.** Hold out complete groups:
   first frequencies, then incidence/polarization, followed by geometry,
   loads, and grounding states. Fit preprocessing and any calibration on
   training groups only. Report errors by frequency, position, terminal,
   and grounding case, not only a pooled loss.
7. **Evaluate worst-case statistics after per-case validation.** Compute
   worst-case response distributions for the project's declared
   angle/geometry/grounding distributions. Compare the PINN with independent
   solver or Monte Carlo estimates and report uncertainty. The background
   paper's objective and distributions may be used for context or an optional
   comparison, but matching its CDF is not required.

Recommended primary metrics are complex relative \(L_2\) error for
distributed sources and \(V/I\) profiles, terminal voltage peak error,
complex \(S\)-parameter errors where port definitions match, CDF quantile
errors, mesh/time refinement sensitivity, and total inference time including
amortized training cost. The baseline solver's error and cost should be
reported alongside the PINN's.

## Research questions to preregister

1. With the same valid distributed source and terminal conditions, can a
   source-aware PINN predict held-out cable \(V/I\) profiles and terminal
   responses more accurately than interpolation and at lower amortized cost
   than repeated conventional solves?
2. Which generalizes: a PINN trained across frequencies, or a source-aware
   model trained across incidence angles, loads, geometry, and shield
   grounding? Evaluate each on complete held-out groups.
3. How much does shield transfer impedance and one-/two-end grounding alter
   the response distributions compared with an unshielded line, and does a
   validated reduced-order source preserve those effects?
4. Are line parameters or source terms identifiable from the available
   spatial and terminal observations? Use sensitivity/Fisher-information
   analysis before interpreting inverse estimates, especially for \(R'\)
   and \(G'\).
5. Does any Maxwell-PINN interface/PML technique improve a defined
   full-wave benchmark over a conventional solver at comparable accuracy
   and compute cost? Treat this as a separate question from TL-PINN
   validation.

## References

- Liang et al. (2019), “Worst-Case Wideband Radiated IEMI for Unshielded and
  Shielded Cables: A Statistical Analysis of the Main Influencing Parameters,”
  [DOI](https://doi.org/10.1109/TEMC.2019.2909824).
- The nine methodological papers are linked inline above; the full review
  distinguishes accessible full text, abstract-level evidence, and the one
  bibliographic-only FE-PIRBN record.
