# OpenEMS simulation dataset

`scripts/generate_openems_dataset.py` creates a prototype, frequency-resolved
dataset using the OpenEMS FDTD solver. It is separate from
`data/synthetic_coupling.csv`, which remains the fast synthetic baseline.

The prototype models a single perfect-conductor wire over a finite perfect
conductor ground plate, with resistive loads from each wire end to ground. It
simulates p-polarized plane waves at the requested `theta`/`phi` values. For
each incidence angle, a reference run with the same ground plate but no wire
normalizes the complex load-voltage spectrum by the incident electric-field
spectrum. The CSV therefore contains raw voltage/current spectra and the
frequency-dependent voltage-to-field transfer function; it does not claim
paper-equivalent peak-voltage or shielded-cable results.

## Run

Build OpenEMS with the Python interface, then run the generator from the
OpenEMS Python environment. For example, after installing OpenEMS to
`~/opt/openEMS`:

```bash
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py
```

By default this simulates a 1 m wire of 1 mm radius, 2 cm above ground, with
50 ohm terminations over 300 MHz–1.5 GHz. Three incidence angles and 41
frequency points produce 246 CSV rows. The output is
`data/openems_wire_response.csv`; a companion metadata JSON records the solver
version and modeling assumptions. Angles, dimensions, loads, frequency band,
point count, and output path can be changed with command-line options; use
`--help` to see them.

The default mesh is locally refined near the wire and uses a maximum cell
spacing of approximately lambda/20 at the upper frequency. This is a starting
point, not a convergence certification. Refine the mesh and compare results
before using the values as validated physical data. Shield construction,
dielectric layers, conductor losses, and the original paper's exact angle
definitions are not modeled in this prototype.

## Bounded exploratory pilot

The fine default mesh can require long solver runs. To create a small,
time-bounded exploratory dataset, use a thicker wire, one angle, five frequency
samples, and a fixed 15 ns solver duration:

```bash
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py \
  --theta-deg 45 --wire-radius-m 0.005 --wire-shape rectangular \
  --cells-per-wavelength 10 --frequency-points 5 --max-time-ns 15 \
  --output data/openems_wire_response_pilot.csv
```

`--max-time-ns` disables OpenEMS energy-decay stopping and ends at the specified
simulated duration. The resulting spectrum can be affected by truncated
ringdown and is exploratory, not converged. The larger wire and coarse
frequency sampling also differ from the fine default geometry. The rectangular
bar avoids the automatic mesh refinement around a cylindrical conductor and is
not equivalent to a round wire. The companion metadata records the mesh,
geometry, time limit, and modeling assumptions. Compare longer runs, a
cylindrical wire, and refined meshes before using the response quantitatively.

## Generated pilot result

The current pilot output contains 10 rows: five frequencies from 300 MHz to
1.5 GHz for each 50 ohm termination, at theta=45 degrees. The simulated
transfer magnitudes range from 0.00101 m to 0.02693 m, with the largest sampled
value at the right port and 1.5 GHz. At the fixed time cap, the solver's energy
diagnostic was only about 15 dB down, so these values are not converged
measurements.

![OpenEMS pilot transfer magnitude and phase](../outputs/openems_wire_response_pilot.png)

Files: [CSV](../data/openems_wire_response_pilot.csv),
[metadata](../data/openems_wire_response_pilot.metadata.json), and
[plot](../outputs/openems_wire_response_pilot.png).

## Expanded sweep and response surrogate

The pilot contains too few incidence angles to evaluate a data-informed model.

The expanded CSV contains 476 finite rows across seven incidence angles,
17 frequencies, two load cases, and two ports. Transfer magnitudes range from
0.000324 m to 0.03463 m. A held-out-angle evaluation used 340 training rows,
68 validation rows at theta=45 degrees, and 68 test rows at theta=75 degrees.
On the test angle, linear interpolation between training angles achieved
0.00210 m magnitude MAE, compared with 0.00715 m for the MLP, 0.00742 m for
ridge regression, and 0.00813 m for the training-mean baseline. The MLP's
complex relative L2 error was 1.01, so it did not demonstrate useful complex
response generalization. Validation at theta=45 degrees was also difficult:
the held-out response has a sharp increase that sparse angle samples do not
capture. Treat these metrics as a diagnostic of this coarse sweep, not model
certification.

Artifacts: [expanded CSV](../data/openems_wire_response_expanded.csv),
[metadata](../data/openems_wire_response_expanded.metadata.json),
[transfer sweep plot](../outputs/openems_surrogate/openems_sweep_transfer.png),
[held-out-angle comparison](../outputs/openems_surrogate/openems_surrogate_test.png),
[training curve](../outputs/openems_surrogate/openems_surrogate_training.png),
and [metrics](../outputs/openems_surrogate/openems_surrogate_metrics.json).
The following workflow expands the sweep to seven angles and 17 frequencies
for two left-load conditions while keeping the other geometry and solver
settings fixed:

```bash
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py \
  --theta-deg 0 15 30 45 60 75 90 --wire-radius-m 0.005 \
  --wire-shape rectangular --cells-per-wavelength 10 \
  --frequency-points 17 --max-time-ns 15 --zl-ohm 50 --zr-ohm 50 \
  --output /tmp/openems-load50.csv
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py \
  --theta-deg 0 15 30 45 60 75 90 --wire-radius-m 0.005 \
  --wire-shape rectangular --cells-per-wavelength 10 \
  --frequency-points 17 --max-time-ns 15 --zl-ohm 180 --zr-ohm 50 \
  --output /tmp/openems-load180.csv
.venv/bin/python scripts/aggregate_openems_datasets.py \
  --input /tmp/openems-load50.csv /tmp/openems-load180.csv \
  --output data/openems_wire_response_expanded.csv
.venv/bin/python scripts/train_openems_surrogate.py \
  --input data/openems_wire_response_expanded.csv \
  --validation-angle 45 --test-angle 75
```

The model is a supervised complex-response MLP, not the repository's PDE PINN:
the OpenEMS CSV provides end-port spectra, not voltage/current profiles along
the cable, so the existing telegrapher-equation residual cannot be applied
directly. The script holds out entire incidence angles for validation and test
to avoid leakage across frequencies and ports at the same angle. It compares
the MLP with a ridge-regression baseline and a training-mean baseline; input
and target scaling is fitted on training angles only. Results and figures are
written under `outputs/openems_surrogate/`. The surrogate is restricted to the
simulated geometry and material assumptions and is not a converged physical
model.

## Optional OpenEMS axial voltage/current profiles

The single-wire plane-wave generator can optionally record interior
voltage/current profiles with OpenEMS voltage and current probes. The probes
measure voltage from the ground plane to the wire and current through the wire
cross-section in the \(+x\) line direction. Stations are interior to the
terminal ports. Profile rows include the incidence angles, frequency,
position, endpoint resistances, and reference-run incident-field spectrum;
the profile voltages/currents are complex DFT values in V·s and A·s, and the
incident-field spectrum is in V·s/m. The port response CSV contains the
terminal quantities for the same simulation.

For example, add `--profile-points 33 --profiles-output
data/openems_wire_profiles.csv` to a normal generator invocation. The profile
probe mesh lines are included in both the no-wire reference and loaded-wire
runs so the field normalization uses a matched mesh. A short fixed-duration
pilot can check the extraction plumbing:

```bash
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py \
  --theta-deg 45 --wire-radius-m 0.005 --wire-shape rectangular \
  --cells-per-wavelength 10 --frequency-points 5 --max-time-ns 15 \
  --profile-points 9 --profiles-output /tmp/openems-wire-profiles.csv \
  --output /tmp/openems-wire-response.csv
```

The profile option was exercised with this bounded pilot (45 finite
position/frequency rows); the solver energy was only about 15 dB down at the
time cap. These outputs verify probe-file generation and parsing only. They
are exploratory, not converged validation data. The profiles are for the
unshielded wire-over-ground geometry, not the coaxial cable, and do not by
themselves provide a validated shield transfer impedance or distributed
coax source.

## Coaxial cable simulation figures

`scripts/generate_openems_coax.py` models a 1 m, nominal 50 Ω coaxial line
filled with PTFE (`εr = 2.1`) over the same 300 MHz–1.5 GHz band. OpenEMS
constructs the inner conductor, dielectric, outer conductor, and coaxial ports.
The default dimensions are a 1 mm inner-conductor radius, 3.345 mm dielectric
radius, and 3.8 mm outer-conductor radius. The analytic TEM impedance is about
50 Ω. Conductors are ideal PEC and dielectric loss is not modeled.

Run the solver and create the figures with the OpenEMS Python environment
(which also provides Matplotlib):

```bash
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_coax.py
"$HOME/opt/openEMS/venv/bin/python" scripts/plot_openems_coax.py
```

The default mesh uses 0.25 mm transverse spacing and 5 mm axial spacing. The
simulation writes the complex S-parameter sweep and a companion metadata
file under `data/`. The plotting command writes the geometry, S-parameter,
characteristic-impedance, and TEM electric-field figures under
`outputs/openems_coax/`. The field figure reconstructs the ideal TEM radial
profile using the simulated port voltage; it is not an OpenEMS full-volume
field dump. The finite mesh and fixed solver duration are exploratory, not a
mesh/time-convergence certification. Use the metadata to inspect the exact
mesh and assumptions before interpreting results quantitatively.

The default 17-point run measured S11 from -40.44 to -37.12 dB and S21 from
-0.00035 to +0.00082 dB. The extracted real line impedance ranged from
50.990 Ω to 51.054 Ω, within 2.12% of the analytic 49.994 Ω. These results
are for the lossless PEC/PTFE model, not a real lossy cable. S-parameters are
normalized to 50 Ω; the line impedance is extracted separately from the port
fields.

![OpenEMS coax geometry](../outputs/openems_coax/coax_geometry.png)

![OpenEMS coax S-parameters](../outputs/openems_coax/coax_s_parameters.png)

Additional figures: [characteristic impedance](../outputs/openems_coax/coax_impedance.png)
and [TEM field reconstruction](../outputs/openems_coax/coax_tem_field.png).

## Coax spatial profiles and PINN validation

The coax generator also records complex voltage and current at passive axial
monitors. By default, the profile CSV has 33 stations from 0.1 m to 0.9 m,
including the two port reference planes. Voltage is normalized by the incident
voltage at Port 1; current is normalized as `Z0*I/Vinc`. The profile metadata
records the monitor positions, normalization, Gaussian excitation, PEC
transverse boundaries, and PML-absorbed axial boundaries. These conditions do
not represent a separately terminated 50 Ω cable.

Generate the response and profiles, then train the coax-specific PINN and make
the withheld-frequency figures:

```bash
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_coax.py
.venv/bin/python scripts/train_openems_coax_pinn.py
```

The hard-constrained PINN learns frequency-dependent forward/reflected wave
coefficients and calibrates one effective propagation factor from training
frequencies only. This accounts for the approximately 4% OpenEMS mesh
dispersion measured here; the analytical spatial form satisfies the resulting
lossless TEM telegrapher equations. Complete frequency groups are split before
training: 11 of the 17 default frequencies for training, 3 for validation, and
3 withheld for evaluation. The evaluation compares complex profile
errors with linear interpolation using training frequencies only. It also
reconstructs S11 and S21 from the predicted voltage/current waves at the two
reference planes and compares them with the OpenEMS sweep. Metrics and the
training history are written to
`outputs/openems_coax_pinn/coax_pinn_metrics.json`; figures compare the
withheld spatial profiles, reconstructed S-parameters, and training history.
For the default run, the PINN profile relative-L2 errors were 3.32% for
voltage and 3.88% for current, versus 42.84% and 42.86% for frequency
interpolation. The reconstructed S21 relative-L2 error was 3.06%, versus
62.67% for interpolation. S11 is much smaller (about -40 to -37 dB): its dimensionless
absolute RMSE was 0.0177 for the PINN and 0.00383 for interpolation, so the
PINN did not improve that metric. Reconstructing S11/S21 directly from the
OpenEMS profiles matches the port sweep within about `6.2e-5` complex RMSE,
confirming the current orientation and reference-plane reconstruction.

![Withheld-frequency coax V/I profiles](../outputs/openems_coax_pinn/coax_pinn_profile_test.png)

![Withheld-frequency S-parameter comparison](../outputs/openems_coax_pinn/coax_pinn_sparameters_test.png)

![Coax PINN training history](../outputs/openems_coax_pinn/coax_pinn_training.png)

The validation tests interpolation across frequency for this fixed simulated
coax; it does not validate generalization to new geometries or real cable
losses. The PINN uses OpenEMS profiles as observations in addition to the
analytical lossless TEM solution. The learned phase factor compensates for
this FDTD mesh only; it is not a physical material-property adjustment. The
FDTD mesh and solver duration remain exploratory rather than a convergence
study.
