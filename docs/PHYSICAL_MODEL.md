# Physical model definition

## Scope of the first physical case

The first executable physical case is the paper's canonical unshielded
common-mode wire over a perfectly conducting ground plane. It is a reduced
field-to-line model, not a full reproduction of the paper's FIT model. Its
purpose is to test whether a physically derived distributed source can drive
the existing lossy-line/PINN workflow.

| Quantity | Value or definition | Status |
|---|---|---|
| Wire length \(L\) | 1 m | Fixed initial scenario |
| Wire diameter | 2 mm (\(a=1\) mm) | Paper's common reference case |
| Height \(h\) | 1 cm | Paper's common reference case |
| Ground | Infinite PEC plane | Reduced model idealization; OpenEMS comparison uses a finite plate |
| Line load at each end | 50 \(\Omega\) baseline | Common matched-load case; other paper cases vary the far-end load |
| Band | 300 MHz–1.5 GHz | Application band |
| Incident angle laws | \(\theta\sim U[0,90^\circ]\), \(\phi,\eta\sim U[0,360^\circ]\) | Independent paper-style baseline, with the coordinate convention in `FIELD_TO_LINE_COUPLING.md` |
| Line parameters | Quasi-TEM \(L',C'\); optional copper surface-loss \(R'\); \(G'=0\) for air and ideal ground | Formula and loss option must be recorded in run metadata |
| Excitation | PEC-reflected plane wave; no arbitrary manufactured source | Derived in `FIELD_TO_LINE_COUPLING.md` |

The source amplitude \(E_0(\omega)\) is a transfer-function normalization,
not an assumed attack amplitude. For worst-case pulse calculations, use the
paper's fixed incident energy density \(W=1\text{ mJ/m}^2\) and explicitly
state the Fourier/Parseval convention. For fixed-waveform tests, normalize the
waveform to that energy before reporting terminal voltage.

## Line parameter approximation

For a round wire of radius \(a\) at height \(h\), with \(h\gg a\), in air over
an ideal ground plane:

\[
L'=\frac{\mu_0}{2\pi}\ln\!\frac{2h}{a},\qquad
C'=\frac{2\pi\epsilon_0}{\ln(2h/a)},\qquad G'=0.
\]

The initial **lossless paper-like case** sets \(R'=0\). A separately labelled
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

## Stage 2 decision

Proceed to an unshielded reduced-order reference implementation and a
one-case OpenEMS comparison. Do not proceed to a shielded CDF or claim
paper-level validation. Reconsider the Agrawal TL path if its source or
terminal response fails the independent full-wave comparison.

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
  for paper-level statistical claims.

  ## Stage 3 comparison result

  A one-angle p-polarized OpenEMS pilot was completed for \(\theta=45^\circ\),
  \(\phi=0^\circ\), \(L=1\) m, \(h=1\) cm, \(a=1\) mm, and 50-ohm terminations.
  Both the reference PEC-ground run and loaded-wire run reached the solver's
  \(-40\) dB energy-decay criterion (145,632 and 146,816 timesteps,
  respectively). The CSV contains 21 frequencies from 300 MHz to 1.5 GHz.

  This setup is not a mesh/time-convergence certificate; it is the first
  independent full-wave comparison. It does not pass the project model gate:
  for the lossless and copper candidates, complex relative \(L_2\) was about
  1.58, magnitude relative \(L_2\) was about 0.465, and phase-RMSE was about
  112 degrees. Peak-magnitude error was not within 10%.

  The current result blocks PINN, PCE, Bayesian optimization, Sobol, and robust
  worst-case stages for this reduced model. It also remains a different
  geometry and scope from the 2019 shielded/unshielded cable study. The
  comparison figure and JSON metrics are in
  [`../outputs/radiated_iemi/`](../outputs/radiated_iemi/).
