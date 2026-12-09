"""Regression: continuous presence and exact message claims are different."""
from scripts.rp1 import covertype_robustness_v1 as run

def test_partial_message_can_pass_calibrated_presence():
    positive=dict(score=.9,claim_valid=False,payload_match=False)
    clean=dict(score=.5,claim_valid=False)
    result=run.decision(positive,clean,clean,[dict(score=.6) for _ in range(59)],.8)
    assert result['positive_accepted'] and result['detection_checks_pass']
    assert not positive['payload_match']

def test_wrong_claim_score_is_not_censored_by_inexact_payload():
    wrong=dict(score=.9,claim_valid=False,payload_match=False)
    assert run.score(wrong)==.9
    result=run.decision(dict(score=1),dict(score=.5),dict(score=.5),
                        [dict(score=run.score(wrong))]+[dict(score=.5) for _ in range(58)],.8)
    assert result['wrong_family_false_count']==1
    assert not result['detection_checks_pass']

def test_negative_content_acceptance_blocks_pass_even_with_exact_payload():
    positive=dict(score=1,claim_valid=True,payload_match=True)
    result=run.decision(positive,dict(score=.5),dict(score=.9,claim_valid=False),
                        [dict(score=.6) for _ in range(59)],.8)
    assert result['other_data_accepted'] and not result['detection_checks_pass']
