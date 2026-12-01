# Physical model definition

## Scope of the first physical case

The first executable physical case is an unshielded common-mode wire over a
perfectly conducting ground plane. It is a reduced field-to-line model,
motivated in part by the background paper's canonical geometry, but it is not
intended to reproduce that paper's FIT model. Its purpose is to test whether a
physically derived distributed source can drive a line/PINN workflow.

| Quantity | Value or definition | Status |
|---|---|---|
| Wire length \(L\) | 1 m | Fixed initial scenario |
| Global x-origin | 0 m by default; \(-L/2\) for the centered OpenEMS wire | Explicit phase-reference offset |
| Wire diameter | 2 mm (\(a=1\) mm) | Initial reference geometry |
| Height \(h\) | 1 cm | Initial reference geometry |
| Ground | Infinite PEC plane | Reduced model idealization; OpenEMS comparison uses a finite plate |
| Line load at each end | 50 \(\Omega\) baseline | Initial matched-load scenario |
| Band | 300 MHz–1.5 GHz | Initial wideband scenario; may be changed for the research question |
| Incident angle laws | \(\theta\sim U[0,90^\circ]\), \(\phi,\eta\sim U[0,360^\circ]\) | Optional initial uncertainty distribution, documented in `FIELD_TO_LINE_COUPLING.md` |
| Line parameters | Quasi-TEM \(L',C'\); optional copper surface-loss \(R'\); \(G'=0\) for air and ideal ground | Formula and loss option must be recorded in run metadata |
| Excitation | PEC-reflected plane wave; no arbitrary manufactured source | Derived in `FIELD_TO_LINE_COUPLING.md` |

The source amplitude \(E_0(\omega)\) is a transfer-function normalization,
not an assumed attack amplitude. For worst-case pulse calculations, select
and document an incident-energy constraint and Fourier/Parseval convention.
The 1 mJ/m\(^2\) value from the background paper is one possible initial
scenario, not a required setting. For fixed-waveform tests, normalize the
waveform to its declared energy before reporting terminal voltage.

## Line parameter approximation

For a round wire of radius \(a\) at height \(h\), with \(h\gg a\), in air over
an ideal ground plane:

\[
L'=\frac{\mu_0}{2\pi}\ln\!\frac{2h}{a},\qquad
C'=\frac{2\pi\epsilon_0}{\ln(2h/a)},\qquad G'=0.
\]

The initial **lossless baseline** sets \(R'=0\). A separately labelled
**copper-loss scenario** may use surface impedance
\(R_s=\sqrt{\pi f\mu_0/\sigma_{\rm Cu}}\) and
\(R'=R_s/(2\pi a)\), neglecting ground-return loss. Copper conductivity is a
declared material assumption, not a value supplied by the paper. Report both
scenarios if loss is found necessary for numerical conditioning or to explain
response differences.

These quasi-static per-unit-length expressions are an approximation for an
electrically long radiating structure. They do not model radiation loss,
finite ground, end fringing, or cross-section modes. Comparison with OpenEMS
must establish the error regime.

## Boundary and response quantities

Use the scattered-voltage line system and current orientation stated in
[`FIELD_TO_LINE_COUPLING.md`](FIELD_TO_LINE_COUPLING.md). Report:

- complex voltage/current profiles along the line;
- physical left and right load voltages;
- terminal waveforms reconstructed with a declared positive-frequency
  spectrum and a real-signal convention;
- maximum voltage in the declared time window;
- a separate worst-case-spectrum response for each angle configuration.

Do not compare normalized profile error with dimensional voltage values.
Compare the same line geometry, field definition, terminations, and window
when using OpenEMS.

## Shielded branch: defined, not yet executable

The shielded line must include an inner conductor and dielectric, shield
transfer impedance \(Z_t(f)\), external shield-current distribution, inner
line RLCG, inner terminal loads, and independent shield grounding impedances
at both ends. The coupling source is \(Z_t(f)I_{\rm sh,ext}(x,f)\), subject
to the transfer-impedance convention and current direction.

The current repository has an ideal PEC/PTFE coax driven from a port. That
case validates a coax profile/PINN pipeline only; it cannot supply braid
transfer impedance or the external shield current under plane-wave exposure.
No shielded radiated-IEMI result will be reported until both quantities are
obtained from traceable data or an independently converged full-wave/MoM
calculation.

## Current modeling decision

The source-conditioned unshielded PINN and OpenEMS comparison workflow now
exist, but neither establishes a validated radiated-IEMI predictor. The PINN
has only been benchmarked against the reduced Agrawal model's `solve_ivp`
reference; its best held-out-frequency result is worse than linear
interpolation, and physics fine-tuning has not improved validation error.
OpenEMS time- and mesh-convergence are also incomplete. Do not report physical
worst-case statistics or a shielded response distribution until these gates
are passed and the shield source, transfer impedance, and grounding model are
independently supported. Exact agreement with the background paper is not a
gate.

## Stage 3 proposed acceptance gate

These are project criteria, not thresholds claimed by the cited papers:

- The analytic transfer-matrix result and independent `solve_ivp` BVP must
  agree to relative complex \(L_2\le 10^{-6}\) on tested deterministic cases.
- OpenEMS terminal transfer must change by at most 5% in complex relative
  \(L_2\) between two successive mesh refinements and two successive
  simulation-time/convergence settings.
- After that convergence check, the reduced model must achieve complex
  relative \(L_2\le 10\%\) over the comparison band and peak-magnitude error
  \(\le 10\%\) for each reference case before it is accepted as quantitatively
  predictive. Otherwise, report it as an approximate model and do not use it
  for physical worst-case or statistical claims.

## Stage 3 comparison result

The phase reference is now explicit: `E0` is defined at global \(x=0\), while
the OpenEMS wire is centered there and its left endpoint is at \(x=-L/2\).
The reduced line model applies the corresponding
\(\exp(-j k_x x_{\mathrm{origin}})\) phase. Correcting this convention changed
the retained 21-frequency comparison from complex relative \(L_2\approx1.584\)
and phase RMSE \(112.3^\circ\) to \(0.626\) and \(45.9^\circ\) for the
lossless model. Magnitude relative \(L_2\) remains \(0.465\), and peak error
remains \(11.7\%\). The copper-loss candidate gives complex relative
\(L_2=0.625\), magnitude relative \(L_2=0.464\), phase RMSE \(45.8^\circ\),
and peak error \(11.8\%\). Neither candidate passes the 10% accuracy gates.
The retained data are still a single-mesh/single-window comparison, not a
convergence certificate.

A separate lambda/10 cylindrical-wire pair used identical parameters and
frequency grids with 20.5 ns and 30 ns windows. The reproducible comparison
script reports complex relative changes of 10.1% for terminal transfer,
13.5% for normalized profile voltage, and 5.1% for normalized profile
current. Each exceeds the 5% time-convergence gate. The response and profile
CSVs plus metadata are retained under
[`../data/openems_diagnostics/`](../data/openems_diagnostics/) as diagnostic
data, not as validated reference data. Mesh convergence has not been tested.

The comparison validates the model, not agreement with the 2019 study. These
results block physical PINN claims, PCE, Bayesian optimization, Sobol analysis,
and worst-case statistics for the reduced model until the independent
reference converges and the reduced model passes its declared accuracy gates.
