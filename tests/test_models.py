import pytest
from pydantic import ValidationError

from discovery import config
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Judgement,
    Level,
    QueryIntent,
    RejectionReason,
    RunLog,
    RunStatus,
    SearchQuery,
    Source,
    Stage,
    Volatility,
)


def make_input(**kw) -> DiscoveryInput:
    fields = {
        "certification_id": 1,
        "certification_slug": "aws-saa-c03",
        "certification_name": "AWS Certified Solutions Architect - Associate (SAA-C03)",
        "exam_domain_id": 2,
        "exam_domain_name": "Design secure access to AWS resources",
        "level": Level.BEGINNER,
    }
    return DiscoveryInput(**(fields | kw))


def make_candidate(url: str = "https://www.example.com/a?utm_source=x") -> Candidate:
    return Candidate(
        url=url,
        title="IAM basics",
        source=Source.WEB_SEARCH,
        query=SearchQuery(text="IAM roles explained", intent=QueryIntent.EXPLAINED),
    )


def test_library_key_is_domain_and_level():
    assert make_input().library_key == (2, Level.BEGINNER)


def test_input_is_immutable_and_level_validated():
    inp = make_input()
    with pytest.raises(ValidationError):
        inp.level = Level.ADVANCED
    with pytest.raises(ValidationError):
        make_input(level="expert")


def test_candidate_domain_prefers_canonical_url_and_strips_www():
    c = make_candidate()
    assert c.domain == "example.com"
    c.url_canonical = "https://docs.aws.amazon.com/iam/"
    assert c.domain == "docs.aws.amazon.com"


def test_rejection_is_recorded_in_run_log():
    kept, dropped = make_candidate("https://a.com/1"), make_candidate("https://b.com/2")
    dropped.reject(Stage.FETCH, RejectionReason.TOO_SHORT, "212 words")
    log = RunLog(input=make_input())
    log.record_rejections([kept, dropped])
    assert not kept.rejected and dropped.rejected
    assert log.rejections == {"https://b.com/2": dropped.rejection}


def test_duplicate_rejection_does_not_mask_kept_copy():
    kept, dup = make_candidate("https://a.com/1"), make_candidate("https://a.com/1")
    dup.reject(Stage.CHEAP_VETTING, RejectionReason.DUPLICATE_URL, "same as https://a.com/1")
    log = RunLog(input=make_input())
    log.record_rejections([kept, dup])
    assert log.rejections == {}

    kept.reject(Stage.FETCH, RejectionReason.HTTP_ERROR, "HTTP 404")
    log.record_rejections([kept, dup])
    assert log.rejections == {"https://a.com/1": kept.rejection}


def test_url_in_play_is_never_logged_as_rejected():
    """Gap-fill can pick up a page an earlier round cut at rerank: the old copy keeps its
    rejection, but the log doesn't show a selected URL as rejected."""
    cut, found_again = make_candidate("https://a.com/1"), make_candidate("https://a.com/1")
    cut.reject(Stage.RERANK, RejectionReason.BELOW_RERANK_CUTOFF, "rank 20 of 40")
    log = RunLog(input=make_input())
    log.record_rejections([cut, found_again])
    assert log.rejections == {}


def test_run_log_finish_sets_latency_and_round_trips_json():
    log = RunLog(input=make_input())
    assert log.latency_s is None
    log.finish(RunStatus.COMPLETED)
    assert log.latency_s is not None and log.latency_s >= 0
    assert RunLog.model_validate_json(log.model_dump_json()) == log


def test_judgement_scores_are_enums_not_min_max():
    # Structured outputs ignore minimum/maximum; enums are enforced during generation.
    props = Judgement.model_json_schema()["properties"]
    assert props["relevance"]["enum"] == [1, 2, 3, 4, 5]
    assert "minimum" not in props["relevance"]
    with pytest.raises(ValidationError):
        Judgement(
            relevance=6,
            level_fit="ok",
            quality=3,
            resource_type="text",
            has_exercises=False,
            covers_objectives=[],
            reason="",
        )


def test_config_is_consistent():
    assert sum(config.SCORE_WEIGHTS.values()) == pytest.approx(1.0)
    assert set(config.MAX_AGE_DAYS) == set(Volatility)
    assert not config.DOMAIN_ALLOWLIST & config.DOMAIN_DENYLIST
    assert config.SELECT_MIN <= config.SELECT_MAX
    assert sum(n for _, n in config.DIVERSITY_MINIMUMS) <= config.SELECT_MIN
