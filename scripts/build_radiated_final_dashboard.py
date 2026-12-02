#!/usr/bin/env python3
"""Build a self-contained HTML dashboard from final radiated PINN results."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results/radiated_pinn_final_evaluation"
REPORT_LINK = "../../docs/RADIATED_PINN_GENERALIZATION_RESULTS.md"
OLDER_DASHBOARD_LINK = "../../outputs/radiated_pinn_data_analysis/dashboard.html"


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required dashboard input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required dashboard input is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"dashboard CSV contains no rows: {path}")
    return rows


def _seed_summary(runs: list[dict]) -> dict[str, float | int | None]:
    errors = [
        run["aggregate"]["macro_mean_profile_relative_l2"]
        for run in runs
    ]
    mean = sum(errors) / len(errors)
    sample_sd = (
        (sum((value - mean) ** 2 for value in errors) / (len(errors) - 1))
        ** 0.5
        if len(errors) > 1
        else 0.0
    )
    return {"mean": mean, "sd": sample_sd, "runs": len(runs)}


def _make_summary_rows(summary: dict) -> list[dict[str, str]]:
    rows = []
    for split, methods in summary.items():
        for method, runs in methods.items():
            errors = _seed_summary(runs)
            for metric_group, metric in (
                ("voltage", "voltage_macro_mean"),
                ("current", "current_macro_mean"),
            ):
                values = [
                    run["aggregate"][metric_group + "_macro_mean"]
                    for run in runs
                ]
                if metric_group == "voltage":
                    voltage = values
                else:
                    current = values
            pde = sum(
                run["residuals"]["pde_residual_mse"] for run in runs
            ) / len(runs)
            boundary = sum(
                run["residuals"]["boundary_residual_mse"] for run in runs
            ) / len(runs)
            train_times = [
                run["training_seconds"]
                for run in runs
                if run["training_seconds"] is not None
            ]
            infer_times = [
                run["inference_seconds_per_pass"] for run in runs
            ]
            rows.append(
                {
                    "split": split,
                    "method": method,
                    "error": f'{errors["mean"]:.4f} ± {errors["sd"]:.4f}',
                    "voltage": f'{sum(x["complex_relative_l2"] for x in voltage) / len(voltage):.4f}',
                    "current": f'{sum(x["complex_relative_l2"] for x in current) / len(current):.4f}',
                    "voltage_magnitude": f'{sum(x["magnitude_relative_l2"] for x in voltage) / len(voltage):.4f}',
                    "current_magnitude": f'{sum(x["magnitude_relative_l2"] for x in current) / len(current):.4f}',
                    "voltage_phase": f'{sum(x["phase_rmse_deg"] for x in voltage) / len(voltage):.2f}',
                    "current_phase": f'{sum(x["phase_rmse_deg"] for x in current) / len(current):.2f}',
                    "pde": f"{pde:.6g}",
                    "boundary": f"{boundary:.6g}",
                    "training_seconds": (
                        f"{sum(train_times) / len(train_times):.2f}"
                        if train_times
                        else "historical / n.a."
                    ),
                    "inference_seconds": f"{sum(infer_times) / len(infer_times):.6f}",
                    "seed_count": str(errors["runs"]),
                }
            )
    return rows


def _html_table(rows: list[dict[str, str]]) -> str:
    columns = (
        ("split", "Evaluation split"),
        ("method", "Method"),
        ("error", "Complex error · mean ± seed SD"),
        ("voltage", "Voltage complex L2"),
        ("current", "Current complex L2"),
        ("voltage_magnitude", "Voltage magnitude L2"),
        ("current_magnitude", "Current magnitude L2"),
        ("voltage_phase", "Voltage phase RMSE °"),
        ("current_phase", "Current phase RMSE °"),
        ("pde", "PDE residual MSE"),
        ("boundary", "Boundary residual MSE"),
        ("training_seconds", "Training seconds"),
        ("inference_seconds", "Inference seconds/pass"),
        ("seed_count", "Runs"),
    )
    header = "".join(
        f"<th scope=\"col\">{html.escape(label)}</th>"
        for _key, label in columns
    )
    body = []
    for row in rows:
        cells = "".join(
            f"<td>{html.escape(row[key])}</td>" for key, _label in columns
        )
        body.append(f"<tr>{cells}</tr>")
    return (
        "<div class=\"table-scroll\"><table><thead><tr>"
        + header
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _dashboard_html(summary: dict, profiles: list[dict[str, str]]) -> str:
    known = summary["unseen_frequencies"]
    zscore = _seed_summary(known["zscore"])
    linear = _seed_summary(known["interpolation_linear"])
    angle = _seed_summary(summary["unseen_angle"]["zscore"])
    joint = _seed_summary(summary["unseen_frequency_angle"]["zscore"])
    rows = _make_summary_rows(summary)
    summary_table = _html_table(rows)
    methods = sorted({row["method"] for row in profiles})
    methods_json = json.dumps(methods, ensure_ascii=True)
    profiles_json = json.dumps(profiles, ensure_ascii=True, separators=(",", ":"))
    profiles_json = profiles_json.replace("</", "<\\/")
    zscore_to_linear = zscore["mean"] - linear["mean"]
    joint_control = _seed_summary(
        summary["unseen_frequency_angle"]["pinn"]
    )
    joint_to_control = joint["mean"] - joint_control["mean"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Radiated PINN Controlled Evaluation</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #172b3a; --muted: #526779; --line: #d7e0e8;
      --surface: #fff; --canvas: #f2f6f9; --blue: #2878b5;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: var(--ink); background: var(--canvas); }}
    main {{ max-width: 1540px; margin: auto; padding: 26px; }}
    h1 {{ margin: 0 0 8px; font-size: clamp(1.7rem, 3vw, 2.4rem); }}
    h2 {{ margin: 0 0 15px; font-size: 1.18rem; }}
    p {{ color: var(--muted); line-height: 1.55; }}
    header {{ display:flex; justify-content:space-between; gap:20px; align-items:start; }}
    .tag {{ padding:8px 13px; border-radius:999px; background:#fff0e8; color:#8d4419; font-weight:700; white-space:nowrap; }}
    .notice {{ margin:20px 0; padding:15px 18px; border-left:4px solid #e07a2d; background:white; }}
    .cards {{ display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:13px; margin:18px 0 24px; }}
    .card, section {{ background:var(--surface); border:1px solid var(--line); border-radius:12px; }}
    .card {{ padding:16px; }}
    .label {{ color:var(--muted); font-size:.84rem; }}
    .value {{ margin:7px 0 3px; font-size:clamp(1.3rem,2.1vw,1.8rem); font-weight:750; }}
    .detail {{ color:var(--muted); font-size:.82rem; }}
    section {{ padding:19px; margin-bottom:16px; }}
    .grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:15px; }}
    .wide {{ grid-column:1 / -1; }}
    figure {{ margin:0; }}
    figure img {{ width:100%; height:auto; display:block; border:1px solid var(--line); border-radius:8px; }}
    figcaption {{ margin-top:8px; color:var(--muted); font-size:.86rem; }}
    .table-scroll {{ overflow:auto; max-height:520px; }}
    table {{ border-collapse:collapse; width:100%; font-size:.86rem; font-variant-numeric:tabular-nums; }}
    th,td {{ text-align:right; padding:9px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
    thead th {{ position:sticky; top:0; background:#eef3f7; z-index:1; }}
    th:first-child,td:first-child {{ text-align:left; }}
    .filters {{ display:flex; flex-wrap:wrap; gap:12px; align-items:end; margin:12px 0; }}
    label {{ display:grid; gap:5px; font-size:.86rem; color:var(--muted); }}
    select,input,button {{ font:inherit; padding:8px 10px; border:1px solid #bac8d3; border-radius:6px; background:#fff; color:var(--ink); }}
    button {{ cursor:pointer; }}
    .pager {{ display:flex; align-items:center; gap:10px; margin-top:12px; }}
    .links {{ display:flex; flex-wrap:wrap; gap:14px; }}
    a {{ color:#145e91; }}
    footer {{ color:var(--muted); font-size:.84rem; padding:8px 0 18px; }}
    @media(max-width:1000px) {{ .cards {{grid-template-columns:repeat(3,minmax(0,1fr));}} .grid {{grid-template-columns:1fr;}} .wide {{grid-column:auto;}} }}
    @media(max-width:600px) {{ main {{padding:14px;}} header {{display:block;}} .tag {{display:inline-block;margin-top:8px;}} .cards {{grid-template-columns:repeat(2,minmax(0,1fr));}} }}
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Radiated PINN — controlled generalization results</h1>
      <p>Validation-selected models; grouped synthetic line-model evaluation across known-angle frequency holdouts, an unseen angle, and combined holdouts.</p>
    </div>
    <span class="tag">Diagnostic — not physically validated</span>
  </header>
  <div class="notice">
    Targets come from the reduced lossless Agrawal model. OpenEMS remains
    <strong>not convergence-certified</strong>. The same held-out frequencies
    and angle were reported in earlier project diagnostics; this is not a
    pristine blinded test. See the report for scope and statistical caveats.
  </div>
  <div class="cards">
    <article class="card"><div class="label">Z-score · unseen frequencies</div><div class="value">{zscore["mean"]:.4f} ± {zscore["sd"]:.4f}</div><div class="detail">Macro complex relative L2</div></article>
    <article class="card"><div class="label">Linear interpolation</div><div class="value">{linear["mean"]:.4f}</div><div class="detail">Same four frequencies and six angles</div></article>
    <article class="card"><div class="label">Z-score vs linear</div><div class="value">{zscore_to_linear:+.4f}</div><div class="detail">Difference in macro error</div></article>
    <article class="card"><div class="label">Z-score · unseen angle</div><div class="value">{angle["mean"]:.4f} ± {angle["sd"]:.4f}</div><div class="detail">No interpolation baseline is defined</div></article>
    <article class="card"><div class="label">Z-score · joint holdout</div><div class="value">{joint["mean"]:.4f} ± {joint["sd"]:.4f}</div><div class="detail">Difference vs PINN control: {joint_to_control:+.4f}</div></article>
  </div>
  <div class="grid">
    <section class="wide">
      <h2>Method summary by evaluation split</h2>
      <p>Trainable-model uncertainty is sample SD across three seeds. Residuals use the same second-order finite-difference evaluation on the 33-node grid.</p>
      {summary_table}
    </section>
    <section>
      <h2>Prediction error by split</h2>
      <figure><img src="final_generalization_errors.png" alt="Complex-relative errors by held-out frequency and held-out angle"><figcaption>Error bars show seed SD. The known-angle panel includes linear and cubic interpolation; no interpolation is defined for the held-out angle.</figcaption></figure>
    </section>
    <section>
      <h2>PDE and boundary consistency</h2>
      <figure><img src="final_physics_consistency.png" alt="Finite-difference PDE and boundary residuals across held-out cases"><figcaption>Residuals are normalized diagnostics and do not establish physical validation.</figcaption></figure>
    </section>
    <section class="wide">
      <h2>Per-profile results</h2>
      <p>Filter the complete scored profile table. Each row retains its model, seed, split, angle, frequency, voltage/current complex and magnitude errors, phase RMSE, PDE residual, and boundary residual.</p>
      <div class="filters">
        <label>Split<select id="split-filter"><option value="">All splits</option></select></label>
        <label>Method<select id="method-filter"><option value="">All methods</option></select></label>
        <label>Frequency contains MHz<input id="frequency-filter" type="search" placeholder="e.g. 960"></label>
      </div>
      <div class="table-scroll"><table id="profiles-table"><thead><tr>
        <th>Method</th><th>Seed/run</th><th>Split</th><th>Angle (deg)</th><th>Frequency (MHz)</th>
        <th>Mean complex L2</th><th>V complex L2</th><th>V magnitude L2</th><th>V phase °</th>
        <th>I complex L2</th><th>I magnitude L2</th><th>I phase °</th><th>PDE MSE</th><th>PDE RMS p95</th><th>Boundary MSE</th>
      </tr></thead><tbody></tbody></table></div>
      <div class="pager"><button id="previous-page" type="button">Previous</button><span id="page-status"></span><button id="next-page" type="button">Next</button></div>
    </section>
    <section class="wide">
      <h2>Downloads and documentation</h2>
      <div class="links">
        <a href="per_profile_final.csv">Per-profile CSV</a>
        <a href="paired_test_differences.csv">Paired bootstrap intervals</a>
        <a href="final_test_summary.json">Machine-readable summary</a>
        <a href="evaluation_config.json">Split and exposure metadata</a>
        <a href="{REPORT_LINK}">Full scientific report</a>
        <a href="{OLDER_DASHBOARD_LINK}">Earlier OpenEMS diagnostic dashboard</a>
      </div>
    </section>
  </div>
  <footer>Generated from the versioned final evaluation artifacts. Neural metrics average across seeds; spatial points are not treated as independent samples. No shielded-cable or physical-measurement validation is represented.</footer>
</main>
<script id="profile-data" type="application/json">{profiles_json}</script>
<script>
(() => {{
  const rows = JSON.parse(document.getElementById("profile-data").textContent);
  const pageSize = 30;
  let page = 0;
  const splitSelect = document.getElementById("split-filter");
  const methodSelect = document.getElementById("method-filter");
  const frequencyInput = document.getElementById("frequency-filter");
  const body = document.querySelector("#profiles-table tbody");
  const pageStatus = document.getElementById("page-status");
  const addOptions = (select, values) => values.forEach((value) => {{
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }});
  addOptions(splitSelect, [...new Set(rows.map((row) => row.split))].sort());
  addOptions(methodSelect, {methods_json});
  const render = () => {{
    const frequency = frequencyInput.value.trim().toLowerCase();
    const filtered = rows.filter((row) =>
      (!splitSelect.value || row.split === splitSelect.value) &&
      (!methodSelect.value || row.method === methodSelect.value) &&
      (!frequency || (Number(row.frequency_hz) / 1e6).toFixed(0).includes(frequency))
    );
    const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
    page = Math.min(page, pages - 1);
    body.replaceChildren();
    filtered.slice(page * pageSize, (page + 1) * pageSize).forEach((row) => {{
      const tr = document.createElement("tr");
      [
        row.method, row.run_id, row.split, row.angle_case_deg,
        (Number(row.frequency_hz) / 1e6).toFixed(0),
        row.mean_complex_relative_l2, row.voltage_complex_relative_l2,
        row.voltage_magnitude_relative_l2, row.voltage_phase_rmse_deg,
        row.current_complex_relative_l2, row.current_magnitude_relative_l2,
        row.current_phase_rmse_deg, row.pde_residual_mse,
        row.pde_residual_row_rms_p95, row.boundary_residual_mse
      ].forEach((value) => {{
        const td = document.createElement("td");
        td.textContent = value ?? "";
        tr.appendChild(td);
      }});
      body.appendChild(tr);
    }});
    pageStatus.textContent = `${{filtered.length}} profiles · page ${{page + 1}} of ${{pages}}`;
    document.getElementById("previous-page").disabled = page === 0;
    document.getElementById("next-page").disabled = page >= pages - 1;
  }};
  [splitSelect, methodSelect].forEach((element) => element.addEventListener("change", () => {{ page = 0; render(); }}));
  frequencyInput.addEventListener("input", () => {{ page = 0; render(); }});
  document.getElementById("previous-page").addEventListener("click", () => {{ page -= 1; render(); }});
  document.getElementById("next-page").addEventListener("click", () => {{ page += 1; render(); }});
  render();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing dashboard HTML file",
    )
    args = parser.parse_args()
    output = args.output or args.results_dir / "dashboard.html"
    if output.exists() and not args.overwrite:
        parser.error(
            f"dashboard already exists: {output}; pass --overwrite to replace it"
        )
    summary = _read_json(args.results_dir / "final_test_summary.json")
    profiles = _read_csv(args.results_dir / "per_profile_final.csv")
    required = {
        "method",
        "run_id",
        "split",
        "angle_case_deg",
        "frequency_hz",
        "mean_complex_relative_l2",
        "voltage_complex_relative_l2",
        "voltage_magnitude_relative_l2",
        "voltage_phase_rmse_deg",
        "current_complex_relative_l2",
        "current_magnitude_relative_l2",
        "current_phase_rmse_deg",
        "pde_residual_mse",
        "pde_residual_row_rms_p95",
        "boundary_residual_mse",
    }
    if not profiles or not required.issubset(profiles[0]):
        raise ValueError("per-profile CSV is missing required dashboard metrics")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        _dashboard_html(summary, profiles),
        encoding="utf-8",
    )
    print(f"Dashboard written to {output}")


if __name__ == "__main__":
    main()
