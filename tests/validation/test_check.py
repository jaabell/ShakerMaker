"""validation/compare.py::check: a configured threshold never passes by omission."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "validation"))

from compare import check  # noqa: E402

METRICS = dict(cc_med=0.99, peak_med=1.0, lag_med=1, drm_nrms=0.01)


def test_met_thresholds_pass():
    assert check(METRICS, dict(cc_min=0.97, peak_min=0.85, peak_max=1.15, lag_max_samples=2, drm_layer_nrms_max=0.05)) == []


def test_violated_threshold_fails():
    assert check(METRICS, dict(cc_min=0.995)) == ["cc_med 0.99 < 0.995"]


def test_missing_metric_with_a_threshold_fails_with_the_reason():
    failed = check(METRICS, dict(cc_min=0.97, exact_max_rel=1e-4))
    assert failed == ["exact_max missing (threshold exact_max_rel)"]


def test_every_threshold_without_its_metric_fails():
    failed = check({}, dict(cc_min=0.97, peak_min=0.85, peak_max=1.15, lag_max_samples=2, drm_layer_nrms_max=0.05,
                            exact_max_rel=1e-4, run_max_rel=1e-3))
    assert len(failed) == 7 and all("missing" in f for f in failed)


def test_no_threshold_no_failure_even_without_metrics():
    assert check({}, {}) == []
