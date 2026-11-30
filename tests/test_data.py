import pandas as pd
import pytest

from iemi_pinn.config import ExperimentConfig
from iemi_pinn.data import generate_peak_samples, generate_synthetic_dataset
from iemi_pinn.visualization import plot_cdf


def test_synthetic_dataset_has_both_cables_and_parameters():
    df = generate_synthetic_dataset(ExperimentConfig(), n=20)
    assert set(df["cable"]) == {"unshielded", "shielded"}
    assert set(df["length_m"]) >= {1.0}
    assert (df["peak_max_v"] >= 0).all()


def test_peak_samples_preserve_each_angle_draw():
    cases = [
        {
            "cable": "unshielded",
            "length_m": 1.0,
            "height_m": 0.01,
            "zl_ohm": 50.0,
            "zr_ohm": 10.0,
        }
    ]
    samples = generate_peak_samples(
        ExperimentConfig(), n=12, cases=cases
    )
    assert len(samples) == 12
    assert samples["sample_id"].nunique() == 12
    assert "peak_v" in samples
    assert {"theta_rad", "phi_rad", "eta_rad"} <= set(samples.columns)
    assert samples["theta_rad"].between(0, 0.5 * 3.141592653589793).all()
    assert (samples["peak_v"] >= 0).all()
    repeated = generate_peak_samples(
        ExperimentConfig(), n=12, cases=cases
    )
    pd.testing.assert_frame_equal(samples, repeated)


def test_cdf_rejects_aggregated_case_maxima(tmp_path):
    summary = pd.DataFrame({
        "length_m": [1.0, 2.0],
        "peak_max_v": [10.0, 20.0],
    })
    with pytest.raises(ValueError, match="individual angle-sample"):
        plot_cdf(summary, "length_m", tmp_path / "cdf.png")
