import numpy as np
import torch

from iemi_pinn.radiated_experiments import (
    ENCODING_VARIANTS,
    ExperimentRadiatedWirePINN,
)
from scripts.evaluate_radiated_final import (
    HELDOUT_ANGLE_DEG,
    _stack_heldout_angle,
    _training_frequency_indices,
)
from scripts.run_radiated_baselines import (
    ANGLE_CASES_DEG,
    FREQUENCY_POINTS,
    PROFILE_POINTS,
    TEST_FREQUENCY_INDICES,
    VALIDATION_FREQUENCY_INDICES,
    _component_metrics,
    _interpolation_predictions,
)


def _synthetic_profiles():
    frequencies = np.arange(7, dtype=float)
    training_indices = (0, 2, 4, 6)
    validation_indices = (3,)
    profiles = {}
    positions = np.linspace(0.0, 1.0, PROFILE_POINTS)
    for angle_index, _angles in enumerate(ANGLE_CASES_DEG):
        for frequency_index in training_indices + validation_indices:
            features = np.zeros((PROFILE_POINTS, 16), dtype=np.float32)
            features[:, 0] = positions
            features[:, 1] = frequencies[frequency_index] / 1.5e9
            features[:, 15] = 1.0
            targets = np.full(
                (PROFILE_POINTS, 4),
                100.0 * angle_index + 2.0 * frequencies[frequency_index],
                dtype=np.float32,
            )
            profiles[(angle_index, frequency_index)] = (features, targets)
    return profiles, frequencies, training_indices, validation_indices


def test_frequency_interpolation_keeps_angle_profiles_aligned():
    profiles, frequencies, training_indices, validation_indices = (
        _synthetic_profiles()
    )
    for kind in ("linear", "cubic"):
        features, targets, predictions, metadata = _interpolation_predictions(
            profiles,
            frequencies,
            training_indices,
            validation_indices,
            kind,
        )

        assert len(metadata) == len(ANGLE_CASES_DEG)
        for profile_index, _angle in enumerate(ANGLE_CASES_DEG):
            start = profile_index * PROFILE_POINTS
            stop = start + PROFILE_POINTS
            expected = 100.0 * profile_index + 2.0 * frequencies[3]
            np.testing.assert_allclose(predictions[start:stop], expected)
            np.testing.assert_allclose(
                targets[start:stop],
                profiles[(profile_index, validation_indices[0])][1],
            )
            np.testing.assert_allclose(
                features[start:stop, 1],
                frequencies[validation_indices[0]] / 1.5e9,
            )


def test_complex_metrics_are_zero_for_identical_profiles():
    target = np.array([1.0 + 1.0j, 0.0 + 0.0j])
    metrics = _component_metrics(target.copy(), target)

    assert metrics["complex_relative_l2"] == 0.0
    assert metrics["magnitude_relative_l2"] == 0.0
    assert metrics["phase_rmse_deg"] == 0.0


def test_encoding_variants_preserve_finite_four_channel_outputs():
    features = np.zeros((5, 16), dtype=np.float32)
    features[:, 0] = np.linspace(0.0, 1.0, len(features))
    features[:, 1] = 0.6
    features[:, 2] = 0.5
    features[:, 11:15] = np.array([0.01, 0.3, 0.0, 0.4])
    model_input = torch.from_numpy(features)

    for variant in ENCODING_VARIANTS:
        model = ExperimentRadiatedWirePINN(
            variant, features, width=8, hidden_layers=2
        )
        prediction = model(model_input)
        assert prediction.shape == (len(features), 4)
        assert torch.isfinite(prediction).all()


def test_final_frequency_split_is_disjoint_and_matches_controlled_split():
    training = set(_training_frequency_indices())
    validation = set(VALIDATION_FREQUENCY_INDICES)
    test = set(TEST_FREQUENCY_INDICES)

    assert len(training) == 13
    assert len(validation) == 4
    assert len(test) == 4
    assert training.isdisjoint(validation)
    assert training.isdisjoint(test)
    assert validation.isdisjoint(test)
    assert training | validation | test == set(range(FREQUENCY_POINTS))


def test_heldout_angle_metadata_and_frequency_order_are_explicit():
    profiles = {
        index: (
            np.full((PROFILE_POINTS, 16), index, dtype=np.float32),
            np.full((PROFILE_POINTS, 4), index, dtype=np.float32),
        )
        for index in (2, 5)
    }
    x, y, metadata = _stack_heldout_angle(
        profiles, (2, 5), np.array([300e6, 360e6, 420e6, 480e6, 540e6, 600e6])
    )

    assert x.shape == (2 * PROFILE_POINTS, 16)
    assert y.shape == (2 * PROFILE_POINTS, 4)
    assert [row["frequency_index"] for row in metadata] == [2, 5]
    assert all(
        row["angle_case_deg"] == "45,0,90" for row in metadata
    )
    assert HELDOUT_ANGLE_DEG == (45.0, 0.0, 90.0)
