import numpy as np
import pytest

from neuroflight.training.reference_ablation_eval import _summary, compare_reference_policies
from neuroflight.training.goal_v2_evaluation import _reference_control_changes, reference_sensitivity_summary


def _race(seed, *, position_rmse, full, ok=False):
    return {
        "seed": seed,
        "task_kind": "race",
        "yaw_mode": "tangent",
        "task_success": ok,
        "completed_horizon": full,
        "hover_success": full,
        "tracking_gate_results": {"rmse_m": ok} if full else None,
        "tracking_precision_success": ok,
        "tracking_rmse_pass_cm": {"3": False},
        "tracking_rmse_m": position_rmse,
        "space_gates": 10,
        "passed_space_gates": 10 if full else 0,
        "effective_speed_m_s": 1.0 if full else None,
        "end_reason": "time_limit" if full else "contact",
        "steady_state_error_m": 0.005,
        "steady_state_yaw_error_deg": 0.1,
        "tail_stable_s": 1.0 if full else 0.0,
    }


def _panel(rows):
    return {"seeds": [row["seed"] for row in rows], "panels": {"C1": {"rows": rows}}}


def test_censored_tracking_stays_out_of_means_and_counts_as_failure():
    completed = _race(1, position_rmse=0.06, full=True)
    incomplete = _race(2, position_rmse=0.001, full=False)
    summary = _summary([completed, incomplete])
    assert summary["episodes"] == 2
    assert summary["full_tracking_windows"] == 1
    assert summary["successes"] == 0
    assert summary["position_rmse_cm"] == 6
    assert summary["end_reasons"] == {"time_limit": 1, "contact": 1}


def test_reference_comparison_pairs_only_matching_complete_routes():
    baseline = _panel([_race(1, position_rmse=0.07, full=True),
                       _race(2, position_rmse=0.004, full=True, ok=True)])
    candidate_rows = [_race(1, position_rmse=0.05, full=True, ok=True),
                      _race(2, position_rmse=0.0001, full=False)]
    contrast = compare_reference_policies(baseline, _panel(candidate_rows))["C1"]["race/tangent"]
    assert contrast["position_rmse_cm"]["delta"] == pytest.approx(-2)
    assert contrast["matched_complete_tracking_windows"] == 1
    assert contrast["baseline_only_complete_tracking_windows"] == 1
    assert contrast["new_failures"] == [2]
    assert contrast["recovered"] == [1]
    assert contrast["success_delta_pp"]["delta"] == 0
    assert contrast["success_delta_pp"]["ci95"][0] < 0 < contrast["success_delta_pp"]["ci95"][1]

    candidate_rows[0]["route_seed"] = 123
    with pytest.raises(ValueError, match="初始状态不一致"):
        compare_reference_policies(baseline, _panel(candidate_rows))


def test_reference_control_sensitivity_masks_only_the_expected_inputs():
    class Policy:
        def predict(self, observations, *, deterministic):
            assert deterministic
            signals = observations[:, [0, 24, 26, 29]]
            return signals, None

    observation = np.zeros(30, dtype=np.float32)
    observation[[0, 24, 26, 29]] = [.8, .5, .25, .75]
    original = observation.copy()
    assert _reference_control_changes(Policy(), observation) == {
        "linear_acceleration": .5, "yaw_acceleration": .25, "future_position": .75, "all": .75,
    }
    np.testing.assert_array_equal(observation, original)
    rows = [
        {"reference_input_sensitivity": {"all": {
            "samples": 1, "mean_max_abs_action_delta": .5, "max_abs_action_delta": .5,
        }}},
        {"reference_input_sensitivity": {"all": {
            "samples": 3, "mean_max_abs_action_delta": .25, "max_abs_action_delta": .4,
        }}},
        {},
    ]
    assert reference_sensitivity_summary(rows) == {
        "all": {"samples": 4, "mean_max_abs_action_delta": .3125, "max_abs_action_delta": .5},
    }
