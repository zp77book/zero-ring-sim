"""Cup #37 | reference-electrode test, latency, force feedback and overflow."""

import numpy as np
import pytest

from zero_ring_sim.cup37_control import (
    Cup37Parameters,
    run_cup37_benchmark,
    run_cup37_signal_probe,
    simulate_cup37,
)


def test_rim_is_freeboard_not_a_cap_on_the_unconstrained_model() -> None:
    closed, opened = run_cup37_benchmark()
    for result in (closed, opened):
        assert result.rim_height_mm == result.freeboard_mm == 9.0
        assert result.theoretical_unconstrained_water_rise_mm == result.water_rise_mm.max()
    assert opened.spilled and opened.water_rise_mm.max() > opened.rim_height_mm
    assert not closed.spilled and closed.water_rise_mm.max() < closed.rim_height_mm
    np.testing.assert_allclose(closed.f_fingers[:, 0], closed.f_fingers[:, 1:].sum(axis=1))


@pytest.mark.parametrize("seed, pulse", [(77, 180.0), (42, 130.0), (7, 240.0)])
def test_shoulder_suppression_and_replay(seed: int, pulse: float) -> None:
    params = Cup37Parameters(seed=seed)
    probe = run_cup37_signal_probe(params, pulse_uv=pulse)
    report = probe.metrics()
    assert report["injected_peak_uv"] == pytest.approx(pulse)
    residual = np.max(np.abs(probe.corrected_uv - probe.baseline_uv))
    assert report["residual_peak_uv"] == pytest.approx(residual)
    assert report["attenuation_db"] == pytest.approx(20 * np.log10(pulse / residual))
    assert residual < 0.05 * pulse
    assert 0 < probe.fast_filter_delay_ms < 8 < probe.envelope_delay_ms
    replay = simulate_cup37(params=params, semg_uv=probe.corrected_uv)
    np.testing.assert_allclose(replay.semg_raw * 1e3, probe.corrected_uv)
    assert replay.steady_force_p2p < 0.1 and not replay.spilled


def test_probe_is_reproducible_and_conserves_the_baseline() -> None:
    first, second = run_cup37_signal_probe(), run_cup37_signal_probe()
    assert np.array_equal(first.corrected_uv, second.corrected_uv)
    assert np.array_equal(first.baseline_uv, simulate_cup37().semg_raw * 1000)
    assert first.metrics() == second.metrics()
    with pytest.raises(ValueError):
        simulate_cup37(semg_uv=first.corrected_uv[:-1])
    with pytest.raises(ValueError):
        run_cup37_signal_probe(pulse_uv=0.0)
