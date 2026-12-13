"""Unit tests for DraftConfidenceCalibrator."""
import pytest

from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator

pytestmark = pytest.mark.nogpu


def _populated_calibrator(confidence: float = 0.4) -> DraftConfidenceCalibrator:
    cal = DraftConfidenceCalibrator(confidence=confidence, bin_width=0.1, min_count=5, burn_in=10)
    # bin 9 (~0.95): 90% acceptance; bin 7 (~0.75): 70%; bin 5 (~0.55): 50%; bin 2 (~0.25): 20%
    for score, accepted, total in [
        (0.95, 9, 10),
        (0.75, 7, 10),
        (0.55, 5, 10),
        (0.25, 2, 10),
    ]:
        for i in range(total):
            cal.add_label(score, i < accepted)
    return cal


def test_estimate_before_burn_in_and_sparse_bins():
    cal = DraftConfidenceCalibrator(confidence=0.4, bin_width=1.0, min_count=5, burn_in=10)
    assert cal.estimate(0.5) == 1.0
    for _ in range(9):
        cal.add_label(0.5, False)
    # Still below burn_in
    assert cal.estimate(0.5) == 1.0

    # Spread across sparse bins so total >= burn_in, but no bin reaches min_count
    cal2 = DraftConfidenceCalibrator(confidence=0.4, bin_width=1.0, min_count=5, burn_in=10)
    for b in range(10):
        cal2.add_label(float(b), False)
    assert cal2.estimate(0.5) == 1.0


def test_estimate_lookup_nearest_lower_and_fallback():
    cal = _populated_calibrator(confidence=0.4)
    # Exact bins
    assert cal.estimate(0.95) == pytest.approx(0.9)
    assert cal.estimate(0.75) == pytest.approx(0.7)
    assert cal.estimate(0.55) == pytest.approx(0.5)
    assert cal.estimate(0.25) == pytest.approx(0.2)
    # Between populated bins -> nearest populated bin below
    assert cal.estimate(0.85) == pytest.approx(0.7)
    assert cal.estimate(0.65) == pytest.approx(0.5)
    assert cal.estimate(1.50) == pytest.approx(0.9)
    # Below lowest populated bin -> fallback to lowest populated bin
    assert cal.estimate(0.05) == pytest.approx(0.2)


def test_estimate_cache_invalidation_on_add_and_decay():
    cal = DraftConfidenceCalibrator(confidence=0.4, bin_width=1.0, decay=0.5, min_count=4.0, burn_in=4.0)
    for _ in range(4):
        cal.add_label(1.0, True)
    assert cal.estimate(1.0) == pytest.approx(1.0)
    # Populate a higher bin with 0% acceptance -> cache must invalidate
    for _ in range(4):
        cal.add_label(2.0, False)
    assert cal.estimate(2.0) == pytest.approx(0.0)
    # Decay halves counts below min_count (4 -> 2 < 4) -> falls back to optimistic 1.0
    cal.decay_step()
    assert cal.estimate(2.0) == 1.0


def test_reach_cut_returns_full_block_before_burn_in():
    cal = DraftConfidenceCalibrator(confidence=0.4, burn_in=32)
    assert cal.reach_cut([0.1, 0.1, 0.1, 0.1], floor=2) == 4
    assert cal.reach_cut([0.1, 0.1, 0.1, 0.1]) == 4


def test_reach_cut_truncates_on_cumulative_product():
    cal = _populated_calibrator(confidence=0.4)
    # reach: i=0 -> 0.9, i=1 -> 0.9*0.7 = 0.63, i=2 -> 0.63*0.5 = 0.315 < 0.4 -> cuts at 2
    assert cal.reach_cut([0.95, 0.75, 0.55, 0.95], floor=0) == 2


def test_reach_cut_can_discard_entire_block_with_default_floor():
    cal = _populated_calibrator(confidence=0.4)
    # First position has 0.2 < 0.4 -> default floor=0 returns 0 so low-confidence blocks can be skipped
    assert cal.reach_cut([0.25, 0.95, 0.95]) == 0
    assert cal.reach_cut([]) == 0


def test_reach_cut_respects_floor():
    cal = _populated_calibrator(confidence=0.4)
    # reach drops below 0.4 at i=0 (0.2 < 0.4), but floor=3 holds until i=3
    assert cal.reach_cut([0.25, 0.25, 0.25, 0.25, 0.25], floor=3) == 3
    # floor larger than block length returns full block
    assert cal.reach_cut([0.25, 0.25], floor=3) == 2


def test_reach_cut_keeps_full_block_when_high_confidence():
    cal = _populated_calibrator(confidence=0.4)
    # 0.9^5 = 0.59049 >= 0.4 -> keeps all 5
    assert cal.reach_cut([0.95, 0.95, 0.95, 0.95, 0.95], floor=3) == 5
    assert cal.reach_cut([0.95, 0.95, 0.95, 0.95, 0.95]) == 5
