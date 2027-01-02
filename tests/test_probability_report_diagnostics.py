import pytest

from scripts.research_trend_sr_prob import _wilson_interval


def test_wilson_interval_is_centered_and_bounded_for_observed_rate():
    low, high = _wilson_interval(65, 100)
    assert low < 0.65 < high
    assert 0.0 <= low < high <= 1.0


def test_wilson_interval_handles_zero_and_all_successes():
    zero = _wilson_interval(0, 20)
    all_success = _wilson_interval(20, 20)
    assert zero[0] == 0.0 and zero[1] > 0.0
    assert all_success[0] < 1.0 and all_success[1] == 1.0


@pytest.mark.parametrize("successes,trials", [(-1, 10), (11, 10), (0, 0), (True, 2)])
def test_wilson_interval_rejects_invalid_counts(successes, trials):
    with pytest.raises(ValueError):
        _wilson_interval(successes, trials)
