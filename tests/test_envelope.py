"""Physical checks on the sampled, unsmoothed operating envelope."""

from dataclasses import fields
import json

import numpy as np
import pytest

from zero_ring_sim.jeddah_storm import LANE_HALF_WIDTH, simulate_jeddah
from zero_ring_sim.operating_envelope import (
    END_R_TOL_RAD_S,
    END_Y_TOL_M,
    MAX_ENERGY_RATIO,
    Region,
    reference_points,
    scan_operating_envelope,
)


@pytest.fixture(scope="module")
def sweep():
    # Include exact Jeddah coordinates and off-grid adhesion/speed pairs. The
    # CLI smoke test additionally executes all points of the publication grid.
    return scan_operating_envelope(
        speeds_kph=[80, 100, 120, 140, 157, 160, 180],
        mus=[.10, .14, .24, .32, .42, .48, .527, .58, .65],
    )


def test_trends_across_speed_grip_and_wind(sweep):
    z = sweep.regions
    assert z.shape == (sweep.winds_ms.size, sweep.mus.size, sweep.speeds_kph.size)
    assert set(np.unique(z)) == set(Region)
    assert np.all(z[:, 0, -1] == Region.OUTSIDE)
    assert np.all(z[:, -1, 2] == Region.STABLE)
    # Severity may plateau. It must not improve with higher entry speed or
    # wind, or worsen with increasing grip in this seeded benchmark.
    assert np.all(np.diff(z, axis=2) >= 0)
    assert np.all(np.diff(z, axis=0) >= 0)
    assert np.all(np.diff(z, axis=1) <= 0)
    assert np.any(z[-1] > z[0])
    assert np.any(sweep.controlled.lane_departed)
    assert np.all(z[sweep.controlled.lane_departed] == Region.OUTSIDE)


def test_both_policies_obey_grip_and_brake_only_after_warning(sweep):
    a, b = sweep.raw, sweep.controlled
    for run in (a, b):
        for field in fields(run):
            values = getattr(run, field.name)
            assert values.shape == sweep.regions.shape
            assert np.isfinite(values).all()
        assert np.all(run.max_friction_violation <= 1e-8)
        assert np.all(run.max_healthy_rho <= 1 + 1e-12)
        np.testing.assert_array_equal(run.lane_departed, run.max_abs_y > LANE_HALF_WIDTH)
    np.testing.assert_array_equal(a.boundary_alarm_triggered, b.boundary_alarm_triggered)
    green = sweep.regions == Region.STABLE
    amber = sweep.regions == Region.EARLY_DECEL_REQUEST
    assert np.all(~b.boundary_alarm_triggered[green])
    assert np.all(a.max_healthy_rho[green] < 1)
    np.testing.assert_allclose(a.final_speed_kph[green], b.final_speed_kph[green])
    assert np.all(b.boundary_alarm_triggered[amber])
    assert np.all(b.final_speed_kph[amber] < a.final_speed_kph[amber])
    assert np.all((b.final_speed_kph < sweep.speeds_kph)[amber])
    ok = green | amber
    assert np.all(b.final_abs_y[ok] < END_Y_TOL_M)
    assert np.all(b.final_abs_yaw_rate[ok] < END_R_TOL_RAD_S)
    assert np.all(b.final_energy[ok] <= MAX_ENERGY_RATIO * b.peak_energy[ok])


@pytest.mark.parametrize("enable_decel", [False, True])
def test_batch_matches_scalar_in_a_warned_case(sweep, enable_decel):
    i, j, k = np.argwhere(sweep.regions == Region.EARLY_DECEL_REQUEST)[0]
    case = simulate_jeddah(
        sweep.speeds_kph[k], sweep.mus[j], sweep.winds_ms[i],
        seed=sweep.seed, enable_decel=enable_decel,
    )
    batch = sweep.controlled if enable_decel else sweep.raw
    for field in fields(batch):
        expected = getattr(case, field.name)
        actual = getattr(batch, field.name)[i, j, k]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)


def test_metrics_report_exact_cells_and_reference_winds(sweep):
    summary = json.loads(json.dumps(sweep.metrics(), allow_nan=False))
    assert sum(summary["region_counts"].values()) == sweep.regions.size
    assert summary["integrated_trials"] == 2 * sweep.regions.size
    for grid, section in zip(sweep.regions, summary["slices"], strict=True):
        np.testing.assert_array_equal(grid, [list(map(int, row)) for row in section["region_rows"]])
    # The wind panels are projections for Jiading and Finland. The metadata
    # must retain the original v1 base and peak winds, respectively.
    assert reference_points() == {
        "jiading": (160, .32, 3.5),
        "finland": (140, .14, 20.5),
        "jeddah": (120, .48, 34),
    }
    for name, (speed, mu, wind) in reference_points().items():
        point = summary["reference_points"][name]
        assert (point["v0_kph"], point["mu"], point["wind_magnitude_ms"]) == (speed, mu, wind)


@pytest.mark.parametrize("invalid", [
    {"speeds_kph": []}, {"mus": [[.32]]}, {"winds_ms": [-1]},
    {"mus": [0]}, {"speeds_kph": [100, 99]}, {"winds_ms": [0, np.nan]},
])
def test_invalid_grid_rejected_before_integration(invalid):
    with pytest.raises(ValueError):
        scan_operating_envelope(**invalid)
