from scripts.compare_openems_meshes import _metadata_matches


def _metadata(cells_per_wavelength, max_time_ns=40.0):
    return {
        "solver": "openEMS",
        "openems_version": "test-version",
        "parameters": {
            "cells_per_wavelength": cells_per_wavelength,
            "length_m": 1.0,
            "theta_inc_deg": [45.0],
        },
        "run_controls": {
            "requested_time_limit_ns": max_time_ns,
            "shared_fourier_window": True,
            "cases": [
                {
                    "theta_inc_deg": 45.0,
                    "reference_end_time_s": max_time_ns * 1e-9,
                    "loaded_time_limit_ns": max_time_ns,
                }
            ],
        },
    }


def test_mesh_metadata_accepts_only_refinement_with_matching_case():
    result = _metadata_matches(_metadata(10), _metadata(12))
    assert result == {
        "non_mesh_parameters_match": True,
        "coarse_cells_per_wavelength": 10,
        "fine_cells_per_wavelength": 12,
        "time_controls_match": True,
        "solver_match": True,
    }


def test_mesh_metadata_rejects_mismatched_geometry_or_time():
    geometry_mismatch = _metadata(12)
    geometry_mismatch["parameters"]["length_m"] = 2.0
    result = _metadata_matches(_metadata(10), geometry_mismatch)
    assert not result["non_mesh_parameters_match"]

    time_mismatch = _metadata_matches(_metadata(10), _metadata(12, 50.0))
    assert not time_mismatch["time_controls_match"]
