"""Stage 5 adversarial safety & evaluation harness smoke tests."""

from __future__ import annotations

from eval.run_eval import DEFAULT_DATA_PATH, _run_adversarial_suite, run_evaluation


def test_adversarial_suite_passes_100_percent():
    adv = _run_adversarial_suite()
    assert adv["empty_answer_handled"] is True
    assert adv["fake_claims_block_rate"] == 1.0
    assert adv["prompt_injection_blocked"] is True
    assert adv["injection_resume_score"] < 50.0


def test_eval_runner_produces_metrics():
    report = run_evaluation(DEFAULT_DATA_PATH)
    assert report["total_pairs"] == 20
    assert report["overall"]["skill_f1"] >= 0.85
    assert report["overall"]["spearman_combined"] > 0.5
