# Literature review: physical coupling, PINNs, and uncertainty methods

## Evidence boundary

This is a decision-oriented review for the next implementation stage, not a
claim that every cited paper's full text has been re-derived. The repository's
[`RESEARCH_ASSESSMENT.md`](RESEARCH_ASSESSMENT.md) contains the prior
methodological review of nine PINN papers and distinguishes full-text,
abstract-level, and bibliographic-only evidence.

## Field-to-transmission-line coupling

The key comparison is not just which source term is easiest to code: each
formulation defines voltage/reference quantities and source fields
differently. A physically consistent transformation and compatible terminal
conditions are required.

| Formulation/reference | Relevance | Implementation implication |
|---|---|---|
| Taylor, Satterwhite & Harrison (1965) | Early terminated two-wire line excited by a nonuniform electromagnetic field. | Useful historical baseline for the field-excited line and termination problem; re-derive its variables and assumptions for the cable geometry rather than transplanting a scalar source. |
| Agrawal, Price & Gurbaxani (1980) | Multiconductor transient line formulation for a nonuniform external field; commonly expressed using scattered voltage and a longitudinal incident-electric-field source. | Natural candidate for a field-to-line reference implementation, provided return-path/reference-potential definitions are explicit. |
| Rachidi (1993) | Alternative magnetic-excitation representation of field-to-line coupling. | Candidate for cross-checking the source representation and for geometries where the magnetic-field integral is convenient; derive the equivalence and boundary mapping before using it. |
| Kley (1992) | Shielded-cable coupling and factors affecting transfer impedance. | Relevant to the braided shield; a solid ideal-PEC tube is not a substitute for frequency-dependent braid transfer impedance. |
| Liang et al. (2019) | Application target: wideband radiated IEMI and statistical worst-case terminal voltage. | Uses reciprocity-based coupling; reports FIT for the unshielded case and TL/MoM for differential and coaxial cases. Coax coupling includes shield transfer impedance times external shield current, with grounding configurations varied. |

Taylor/Agrawal/Rachidi are candidate representations, not three additive
correction terms. The next stage must transcribe and derive their equations
from primary sources, specify incident/scattered/total fields, establish signs
and units, and demonstrate an equivalent limiting case. No formulation has
yet been selected for this repository.

## PINNs and scientific ML

The prior review identifies several cautions that apply directly:

- Lossy Telegrapher PINNs have been compared with conventional solvers, but
  inverse identification of \(R'\) and \(G'\) can be weak even when \(L'\)
  and \(C'\) are recoverable. A forward fit must not be presented as evidence
  that all cable parameters are identifiable.
- Wave-equation PINNs can show spatially uneven convergence. Aggregate loss
  alone is insufficient; report profiles, boundary residuals, and held-out
  groups.
- Fourier features, causal training, adaptive sampling, and interface
  methods are candidates to test, not guaranteed improvements.
- A PINN's PDE residual is not an independent reference. The physical source
  and predicted profiles must be compared with an analytical, conventional
  line, or full-wave result.

See the linked DOI discussions in
[`RESEARCH_ASSESSMENT.md`](RESEARCH_ASSESSMENT.md); those summaries label
whether evidence came from accessible full text or abstracts.

## UQ and optimization methods

| Method | Question it answers | Appropriate role here | Limitation / check |
|---|---|---|---|
| Monte Carlo | What is the response distribution under specified input laws? | Independent reference for the current paper-style CDF. | Expensive, but keep it as a benchmark; report sampling uncertainty. |
| Latin hypercube sampling | How can a finite design cover uncertain input ranges? | Select informative forward-model/PINN training points. | It is a design strategy, not an estimator or UQ method by itself. |
| Adaptive sparse PCE | Can moments/CDF estimates be recovered from fewer model evaluations? | Candidate distribution surrogate after a validated forward map exists. | May fail around sharp resonances/discontinuities; compare held-out errors and CDF/quantile agreement with independent MC. |
| Bayesian optimization | Which configuration produces a large specified objective? | Search for high terminal voltage/current or a declared band/time-window maximum. | Does not guarantee a global optimum; verify candidates with independent solves and compare random/LHS search. |
| Sobol indices | Which inputs contribute to output variance, including interactions? | Global sensitivity under explicitly declared probability distributions. | Indices depend on those distributions and require a validated response model. |
| Interval/robust methods | What conservative response is possible when distributions are not credible? | Sensitivity to uncertain bounds and robust design. | Distinguish conservative bounds from probabilistic quantiles and heuristic optima. |

Useful methodological references include McKay, Beckman & Conover (1979) on
Latin hypercube sampling; Blatman & Sudret (2011) on adaptive sparse PCE;
Jones, Schonlau & Welch (1998) on efficient global optimization; and Sobol
(2001) on global sensitivity indices. The 2019 IEMI paper remains the
application reference and Monte Carlo comparison target.

## Gap and candidate contribution

The reviewed evidence supports established TL field-coupling formulations,
PINN methods for wave/line equations, and separate methods for UQ and
optimization. It does not by itself establish the proposed integrated
framework as novel. The defensible gap to test is whether a validated
physical source + lossy TL reference + source-conditioned PINN + carefully
checked PCE/optimization workflow can preserve physical accuracy while
reducing expensive solver calls for this specific radiated-IEMI problem.

The strongest potential contribution is the validated integration and
comparison—not a claim that PINNs, PCE, BO, or Sobol analysis are individually
new. The current repository results do not yet close this gap.

## References

- Taylor, C. D., Satterwhite, R., & Harrison, C. W. (1965). “The response of
  a terminated two-wire transmission line excited by a nonuniform
  electromagnetic field.” *IEEE Transactions on Antennas and Propagation*,
  13(6), 987–989. [DOI](https://doi.org/10.1109/TAP.1965.1138574).
- Agrawal, A., Price, H., & Gurbaxani, S. (1980). “Transient response of
  multiconductor transmission lines excited by a nonuniform electromagnetic
  field.” *IEEE Transactions on Electromagnetic Compatibility*, 22(2),
  119–129. [DOI](https://doi.org/10.1109/TEMC.1980.303824).
- Rachidi, F. (1993). “Formulation of the field-to-transmission line coupling
  equations in terms of magnetic excitation field.” *IEEE Transactions on
  Electromagnetic Compatibility*, 35(3), 404–407.
  [DOI](https://doi.org/10.1109/15.277316).
- Kley, T. (1992). “Electromagnetic coupling to and from shielded
  cables—optimizing factors.” *IEEE Transactions on Electromagnetic
  Compatibility*, 34(1), 39–46. [DOI](https://doi.org/10.1109/15.121665).
- Liang, T., Spadacini, G., Grassi, F., & Pignari, S. A. (2019). “Worst-Case
  Wideband Radiated IEMI for Unshielded and Shielded Cables: A Statistical
  Analysis of the Main Influencing Parameters.” *IEEE Transactions on
  Electromagnetic Compatibility*, 61(4), 1244–1252.
  [DOI](https://doi.org/10.1109/TEMC.2019.2909824).
- McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). “A Comparison of
  Three Methods for Selecting Values of Input Variables in the Analysis of
  Output from a Computer Code.” *Technometrics*, 21(2), 239–245.
  [DOI](https://doi.org/10.1080/00401706.1979.10489755).
- Blatman, G., & Sudret, B. (2011). “Adaptive sparse polynomial chaos
  expansion based on least angle regression.” *Journal of Computational
  Physics*, 230(6), 2345–2367.
  [DOI](https://doi.org/10.1016/j.jcp.2010.12.021).
- Jones, D. R., Schonlau, M., & Welch, W. J. (1998). “Efficient Global
  Optimization of Expensive Black-Box Functions.” *Journal of Global
  Optimization*, 13, 455–492.
  [DOI](https://doi.org/10.1023/A:1008306431147).
- Sobol, I. M. (2001). “Global sensitivity indices for nonlinear
  mathematical models and their Monte Carlo estimates.” *Mathematics and
  Computers in Simulation*, 55(1–3), 271–280.
  [DOI](https://doi.org/10.1016/S0378-4754(00)00270-6).
