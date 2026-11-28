from iemi_pinn.config import ExperimentConfig
from iemi_pinn.data import generate_synthetic_dataset


def test_synthetic_dataset_has_both_cables_and_parameters():
    df = generate_synthetic_dataset(ExperimentConfig(), n=20)
    assert set(df["cable"]) == {"unshielded", "shielded"}
    assert set(df["length_m"]) >= {1.0}
    assert (df["peak_max_v"] >= 0).all()
