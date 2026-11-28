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
