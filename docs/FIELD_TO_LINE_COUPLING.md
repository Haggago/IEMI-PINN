# Field-to-line coupling derivation

## Decision

For the first reduced-order **unshielded wire-over-PEC-ground** model, use
the Agrawal scattered-voltage form. It gives an explicit distributed
longitudinal electric-field source and a clean separation between incident
field, scattered line voltage, and physical terminal voltage. This is a
candidate reduced model for the research objective. The 2019 paper motivates
the application and supplies a useful alternative reciprocity-based method;
reproducing that method or its results is not required.

The shielded-coax model is not yet numerically specified. A physically
defensible implementation needs a frequency-dependent shield transfer
impedance and external shield-current distribution, among other geometry and
grounding details. The background paper describes one way to obtain these
quantities; other validated methods or traceable measurements are acceptable.
The existing ideal port-driven coax contains neither. Do not substitute a
guessed shield source.

## Coordinate and phasor convention

- Ground is the PEC plane \(z=0\); the wire axis is \(x\), at \(z=h\), with
  length \(L\). The reference conductor is the ground plane.
- Let \(u\in[0,L]\) measure distance from the left terminal and let
  \(x=x_{\mathrm{origin}}+u\) be the global coordinate used by the plane-wave
  phase, whose reference \(E_0\) is at global \(x=0\). The reduced-model
  default is \(x_{\mathrm{origin}}=0\); for a wire centered on the OpenEMS
  phase origin, use \(x_{\mathrm{origin}}=-L/2\).
- Positive line current \(I(x)\) points in \(+x\).
- Phasors use \(e^{+j\omega t}\); a wave propagating in direction
  \(\hat{\mathbf k}\) has spatial factor \(e^{-j k\hat{\mathbf k}\cdot
  \mathbf r}\).
- Incidence angle \(\theta\) is from the downward ground normal, azimuth
  \(\phi\) is in the ground plane from \(+x\), and polarization \(\eta\) is
  defined below. A cable orientation \(\alpha\) rotates its axis in the
  ground plane.
- \(\mathbf E^e\) denotes the incident plus PEC-reflected field in the
  absence of the wire. It is not the field scattered by the wire.

## Incident plane wave and ground reflection

Let

\[
\begin{aligned}
\mathbf q&=(\cos\phi,\sin\phi,0),&
\mathbf s&=(-\sin\phi,\cos\phi,0),\\
\hat{\mathbf k}_i&=\sin\theta\,\mathbf q-\cos\theta\,\hat{\mathbf z},&
\hat{\mathbf k}_r&=\sin\theta\,\mathbf q+\cos\theta\,\hat{\mathbf z},\\
\mathbf p_i&=\cos\theta\,\mathbf q+\sin\theta\,\hat{\mathbf z},&
\mathbf p_r&=\cos\theta\,\mathbf q-\sin\theta\,\hat{\mathbf z}.
\end{aligned}
\]

The incident polarization is
\(\mathbf e_i=\cos\eta\,\mathbf s+\sin\eta\,\mathbf p_i\). For a PEC plane,
the reflected amplitudes are \(-1\) for these tangentially consistent s and p
bases, so

\[
\mathbf E^e(\mathbf r,\omega)=E_0(\omega)\left[
\mathbf e_i e^{-jk\hat{\mathbf k}_i\cdot\mathbf r}
-\left(\cos\eta\,\mathbf s+\sin\eta\,\mathbf p_r\right)
e^{-jk\hat{\mathbf k}_r\cdot\mathbf r}\right].
\]

Here \(k=\omega/c_0\); \(E_0\) is the incident amplitude at the ground-plane
origin. The formula imposes zero tangential electric field at the PEC plane.
For a wire oriented at azimuth \(\alpha\), set
\(\phi_r=\phi-\alpha\) and \(k_x=k\sin\theta\cos\phi_r\). Along the wire,

\[
\frac{E^e_\parallel(x,h,\omega)}{E_0(\omega)}
=s_x(\omega)e^{-jk_xx},\quad
s_x=2j\sin(kh\cos\theta)
\left[-\cos\eta\sin\phi_r+
\sin\eta\cos\theta\cos\phi_r\right].
\]

The incident-field potential contribution to the conductor-to-ground voltage
is defined as

\[
V_e(x,\omega)=-\int_0^h E^e_z(x,z,\omega)\,dz
=E_0(\omega)v_e(\omega)e^{-jk_xx},
\]

\[
v_e=-2\sin\eta\sin\theta\,
\frac{\sin(kh\cos\theta)}{k\cos\theta}.
\]

At \(\cos\theta=0\), evaluate the ratio by its continuous limit \(h\).
\(s_x\) is dimensionless and \(v_e\) has units of metres, so \(E_0s_x\) is
V/m and \(E_0v_e\) is V. At zero field, both the distributed and boundary
forcing vanish.

## Agrawal line equations and terminals

For scattered voltage \(V_s=V_{\rm total}-V_e\), use the local line
coordinate \(u\in[0,L]\):

\[
\frac{dV_s}{du}+Z'(\omega)I=E^e_\parallel(x_{\mathrm{origin}}+u,h,\omega),
\qquad
\frac{dI}{du}+Y'(\omega)V_s=0,
\]

where \(Z'=R'+j\omega L'\) in \(\Omega/\mathrm m\), and
\(Y'=G'+j\omega C'\) in \(\mathrm S/\mathrm m\). The physical voltage is
\(V_{\rm total}=V_s+V_e\). With the stated \(+x\) current direction and
loads from wire to ground,

\[
V_{\rm total}(u=0)=-Z_L I(u=0),\qquad
V_{\rm total}(u=L)=Z_R I(u=L).
\]

These are not homogeneous boundary conditions on \(V_s\): \(V_e\) must be
included at both endpoints. The equations permit complex, frequency-dependent
loads; the current reference solver accepts constant complex load impedances
per model instance. The output of interest is the physical load voltage
\(V_L=V_{\rm total}(u=0)\).

Translating the line coordinate origin applies the common source phase
\(\exp(-j k_x x_{\mathrm{origin}})\) to the source and incident potential.
`WireOverGround.origin_x_m` carries this offset; it changes the reference
phase, not the response magnitude.

For a frequency-domain solve, set
\(\mathbf y=(V_s,I)^T\),
\[
\frac{d\mathbf y}{du}
=\mathbf M\mathbf y+\mathbf b e^{-jk_x(x_{\mathrm{origin}}+u)},\quad
\mathbf M=\begin{bmatrix}0&-Z'\\-Y'&0\end{bmatrix},\quad
\mathbf b=E_0(s_x,0)^T.
\]
The initial state is determined by the two terminal equations above. This
linear BVP is the deterministic reference for the first unshielded scenario.

## Comparison of formulations

| Formulation | Source/reference representation | Use and decision |
|---|---|---|
| Taylor, Satterwhite & Harrison (1965) | Foundational terminated two-wire line under a nonuniform electromagnetic field. | Retain as a canonical historical check; its two-wire geometry is not the selected single-wire-over-ground implementation. |
| Agrawal, Price & Gurbaxani (1980) | Multiconductor scattered-voltage formulation; longitudinal incident electric field drives the series equation, while terminal mapping accounts for incident potential. | Selected for the first reduced unshielded TL model because source and boundary quantities can be defined explicitly for this geometry. |
| Rachidi (1993) | Equivalent field-to-line formulation with forcing expressed in terms of magnetic excitation; the paper emphasizes its use when excitation fields are measured. | Use as an independent formulation cross-check after deriving the transformation for the same geometry and boundaries. It is not an extra source to add to Agrawal. |
| Liang et al. (2019) | Reciprocity-derived coupling length from a driven antenna's far-field pattern and input impedance; FIT for the unshielded structure and TL/MoM for differential and coaxial structures. | Background on the application and one possible coupling methodology; it is not the required implementation or numerical target. |

The formulations cannot be mixed term-by-term. Any comparison must hold the
phasor sign, conductor/reference definitions, and endpoint conditions fixed;
the magnetic-source form must be obtained by a derived transformation using
Maxwell/Faraday relations.

## Shielded-cable source interface

For a shielded two-conductor line, the interior differential-mode source is
related to exterior shield current by
\[
V_{\rm sh}(x,\omega)=Z_t(\omega)I_{\rm sh,ext}(x,\omega),
\]
where \(Z_t\) is the shield transfer impedance per unit length under a
specified shield-current convention. The paper's method obtains exterior
shield current with MoM and combines it with transfer impedance before
solving the interior TL. A braid requires frequency-dependent transfer
impedance; ideal PEC coax does not provide it.

No values for \(Z_t(\omega)\) or \(I_{\rm sh,ext}(x,\omega)\) are inferred
here. The shielded branch remains blocked until measured, literature-backed,
or independently full-wave-derived data and grounding definitions are
available.

## Stage 2 status

- **Selected:** Agrawal reduced-order model for the first unshielded
  wire-over-PEC scenario.
- **Not selected:** a numeric braided-shield source model.
- **Required checks:** zero excitation, dimensional checks, terminal-sign
  checks, equivalence/limiting-case check, and independent comparison with a
  full-wave reference.
- **Known limitation:** the thin-wire quasi-TEM line approximation does not
  include radiation loss or finite-ground effects; its suitability over
  300 MHz–1.5 GHz must be tested rather than assumed.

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
- Liang, T., Spadacini, G., Grassi, F., & Pignari, S. A. (2019). “Worst-Case
  Wideband Radiated IEMI for Unshielded and Shielded Cables: A Statistical
  Analysis of the Main Influencing Parameters.” *IEEE Transactions on
  Electromagnetic Compatibility*, 61(4), 1244–1252.
  [DOI](https://doi.org/10.1109/TEMC.2019.2909824).
