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

Proceed to an unshielded reduced-order reference implementation and a
one-case OpenEMS comparison. Do not proceed to a shielded response distribution
or make physical claims until its source, transfer impedance, external shield
current, and grounding model are independently supported. Reconsider the
Agrawal TL path if its source or terminal response fails the independent
full-wave comparison. Exact agreement with the background paper is not a gate.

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

  A one-angle p-polarized OpenEMS pilot was completed for \(\theta=45^\circ\),
  \(\phi=0^\circ\), \(L=1\) m, \(h=1\) cm, \(a=1\) mm, and 50-ohm terminations.
  Both the reference PEC-ground run and loaded-wire run reached the solver's
  \(-40\) dB energy-decay criterion (145,632 and 146,816 timesteps,
  respectively). The CSV contains 21 frequencies from 300 MHz to 1.5 GHz and
  is retained at
  [`../data/openems_radiated_agrawal.csv`](../data/openems_radiated_agrawal.csv)
  to make the comparison reproducible.

  This setup is not a mesh/time-convergence certificate; it is the first
  independent full-wave comparison. It does not pass the project model gate:
  for the lossless and copper candidates, complex relative \(L_2\) was about
  1.584, magnitude relative \(L_2\) was about 0.465, phase-RMSE was about
  112.3 degrees, and peak-magnitude errors were 11.7% and 11.8%,
  respectively. The current script and output JSON record that the research
  accuracy thresholds are not met; neither candidate is accepted.

  The current result blocks physical PINN training, PCE, Bayesian optimization,
  Sobol, and robust worst-case stages for this reduced model.   the purpose of the comparison is to validate the selected model, not to
  match the 2019 study. The comparison figure and JSON metrics are in
  [`../outputs/radiated_iemi/`](../outputs/radiated_iemi/).
