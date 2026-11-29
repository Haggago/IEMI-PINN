# IEMI-PINN

Reproducible research code for studying worst-case wideband radiated
intentional electromagnetic interference (IEMI) in unshielded and shielded
cables with a Physics-Informed Neural Network (PINN).

**Reference:** Tao Liang, Giordano Spadacini, Flavia Grassi, and Sergio A.
Pignari, “Worst-Case Wideband Radiated IEMI for Unshielded and Shielded Cables:
A Statistical Analysis of the Main Influencing Parameters,” IEEE Transactions
on Electromagnetic Compatibility, 61(4), 2019, DOI:
10.1109/TEMC.2019.2909824.

## Scope and scientific boundary

The repository implements:

1. the paper's 300 MHz–1.5 GHz, 1 mJ/m^2 worst-case excitation concept;
2. uniformly distributed incidence and polarization angles;
3. a parameterized reciprocity-inspired coupling baseline;
4. lossless frequency-domain telegrapher equations with a PINN residual;
5. Monte Carlo peak-voltage distributions and sensitivity plots;
6. unit tests and reproducible command-line workflows.

The supplied article is used for geometry, equations, parameter ranges,
simulation strategy, and published qualitative conclusions.  It does not
provide the full numerical field databases.  Consequently,
`coupling_length()` is explicitly a **synthetic baseline**, not a substitute
for the paper's FIT/TL/MoM transfer functions.  The repository never labels
synthetic outputs as original experimental or computational measurements.

The current implementation, literature review, and staged validation plan are
documented in [`docs/RESEARCH_ASSESSMENT.md`](docs/RESEARCH_ASSESSMENT.md).
The manufactured-source lossy-line benchmark and its results are documented
in [`docs/FORCED_LOSSY_TL_BENCHMARK.md`](docs/FORCED_LOSSY_TL_BENCHMARK.md).
The Stage 1 audit and research framing are in
[`docs/REPOSITORY_AUDIT.md`](docs/REPOSITORY_AUDIT.md),
[`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md),
[`docs/RESEARCH_PROBLEM.md`](docs/RESEARCH_PROBLEM.md), and
[`docs/RESEARCH_DECISIONS.md`](docs/RESEARCH_DECISIONS.md).
The selected unshielded field-to-line model and its physical assumptions are
documented in [`docs/FIELD_TO_LINE_COUPLING.md`](docs/FIELD_TO_LINE_COUPLING.md)
and [`docs/PHYSICAL_MODEL.md`](docs/PHYSICAL_MODEL.md).

## Physics formulation

For a lossless multiconductor line, the frequency-domain telegrapher equations
are

\[
\frac{dV}{dz}+j\omega L'I=E_s,\qquad
\frac{dI}{dz}+j\omega C'V=0.
\]

The PINN approximates

\[
\mathcal N_\theta(z/L,\omega,L,h,\theta,\phi,\eta,Z_L,Z_R,S)
\rightarrow[\Re V,\Im V,\Re I,\Im I].
\]

Training minimizes a normalized PDE residual plus a small analytic
boundary-matching/data term.  The shield flag is modeled as a parameter in the
network and in the synthetic coupling response; braided-shield transfer
impedance is not yet implemented.

The optimized field from the paper is represented conceptually as

\[
\widehat E_i(\omega)
\propto \widehat L^*(\omega)e^{-j\omega t_0},
\qquad
V_{L,\mathrm{worst}}
=Z_0W_0\sqrt{\frac{1}{\pi}\int_{\omega_1}^{\omega_2}
|\widehat L(\omega)|^2\,d\omega}.
\]

## Installation

Python 3.9+ is recommended.

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Apple/Mac with PyTorch CPU support works with the default requirements.

## Quick start

```bash
# Reproducible synthetic parameter dataset
make data

# Train the PINN
make train

# Produce the sample prediction
make evaluate

# Run parameter sweeps and CDF plots
make sensitivity

# Run a bounded, exploratory OpenEMS pilot (requires OpenEMS)
PATH="$HOME/opt/openEMS/bin:$PATH" \
  "$HOME/opt/openEMS/venv/bin/python" scripts/generate_openems_dataset.py \
  --theta-deg 45 --wire-radius-m 0.005 --wire-shape rectangular \
  --cells-per-wavelength 10 --frequency-points 5 --max-time-ns 15 \
  --output data/openems_wire_response_pilot.csv

# Aggregate multi-condition OpenEMS CSVs and fit a held-out-angle surrogate
.venv/bin/python scripts/aggregate_openems_datasets.py \
  --input /tmp/openems-load50.csv /tmp/openems-load180.csv
.venv/bin/python scripts/train_openems_surrogate.py \
  --input data/openems_wire_response_expanded.csv \
  --validation-angle 45 --test-angle 75

# Run unit tests
make test
```

Outputs are written to `outputs/`; the sample data CSV is in `data/`.
The optional solver-backed prototype and its assumptions are described in
[`docs/OPENEMS_SIMULATION.md`](docs/OPENEMS_SIMULATION.md).

## Repository structure

```text
configs/       reproducible experiment settings
docs/          paper mapping and assumptions
notebooks/     end-to-end workflow
scripts/       data, training, evaluation, and sensitivity entry points
src/iemi_pinn/ modular implementation
tests/         focused physical and model tests
paper.pdf      locally supplied source PDF (not tracked by Git)
paper.txt      extracted source text (not tracked by Git)
```

## Reproducing the original baseline

The original 10^5-angle study cannot be executed exactly without the original
FIT/MoM field databases or a licensed 3D electromagnetic solver.  The repository
reproduces the statistical sampling method and parameter ranges with a
configurable synthetic model.  Set `monte_carlo_samples: 100000` in
`configs/default.yaml` or pass `--samples 100000` to the generation script.
Published Table 1 shielding values are documented in `docs/PAPER_MAPPING.md`;
the repository does not substitute these values as predictions.

## Validation status

- Verify telegrapher residual sign and units with `tests/test_physics.py`.
- Verify data dimensions and both cable classes with `tests/test_data.py`.
- Compare PINN predictions against the analytic and synthetic targets.
- Independent validation requires CST/HFSS/FEKO/NEC or a Maxwell solver plus
  original coupling-length transfer functions.

## Limitations

- No 3D geometry or braided shield transfer impedance.
- Terminal loads are resistive in the current implementation.
- Training uses a normalized, lossless line surrogate.
- Synthetic CDFs are suitable for workflow verification, not scientific
  replacement of the publication's numerical results.
