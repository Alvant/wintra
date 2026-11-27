"""Behavioral acceptance oracle for D-144 model-score integration."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

import pytest

from wintra.lib.model_coherence import (
    CvCoherenceAudit,
    CvCoherenceObservation,
    CvCoherenceResult,
    LegacyCoherenceObservation,
    LegacyCoherenceResult,
    StandardCoherenceAudit,
    StandardCoherenceObservation,
    StandardCoherenceResult,
    WeightedCoherenceObservation,
    WeightedCoherenceResult,
)
from wintra.lib.model_quality import (
    TopicDiversityResult,
    ValidationPerplexityResult,
)
from wintra.lib.model_scores import (
    CONFIRMATORY_METRIC_IDS,
    MODEL_SCORE_METRIC_IDS,
    STRUCTURAL_MISSING,
    VALID,
    aggregate_model_scores,
    validate_model_score_payload,
)


SPECIFIC_TOPICS = tuple(f"specific-{index:02d}" for index in range(20))
BACKGROUND_TOPICS = ("background",)
TOPICS = SPECIFIC_TOPICS + BACKGROUND_TOPICS


def _inputs() -> dict[str, object]:
    weighted_rows = []
    weighted_variants = tuple(
        (relevance, association)
        for relevance in ("posterior", "phi")
        for association in ("pmi", "ppmi", "npmi")
    )
    for topic_index, topic_id in enumerate(TOPICS):
        topic_role = "specific" if topic_index < 20 else "background"
        for relevance, association in weighted_variants:
            role = (
                "diagnostic"
                if topic_role == "background" or association == "pmi"
                else "confirmatory" if relevance == "posterior" else "sensitivity"
            )
            weighted_rows.append(
                WeightedCoherenceObservation(
                    topic_id,
                    topic_role,
                    relevance,
                    association,
                    role,
                    "maximize",
                    VALID,
                    None,
                    {
                        ("posterior", "pmi"): -0.4,
                        ("posterior", "ppmi"): 0.2,
                        ("posterior", "npmi"): -0.1,
                        ("phi", "pmi"): -0.3,
                        ("phi", "ppmi"): 0.3,
                        ("phi", "npmi"): 0.0,
                    }[(relevance, association)]
                    + topic_index / 100.0,
                    5,
                    4,
                    3.0,
                )
            )

    cv_rows = []
    for topic_index, topic_id in enumerate(TOPICS):
        topic_role = "specific" if topic_index < 20 else "background"
        for profile in (10, 20, 50, 100):
            cv_rows.append(
                CvCoherenceObservation(
                    topic_id,
                    topic_role,
                    profile,
                    "diagnostic"
                    if topic_role == "background"
                    else "confirmatory" if profile == 10 else "sensitivity",
                    "maximize",
                    VALID,
                    None,
                    float(topic_index) + profile / 1000.0,
                )
            )

    standard_rows = []
    for topic_index, topic_id in enumerate(TOPICS):
        topic_role = "specific" if topic_index < 20 else "background"
        for profile in (10, 20, 50, 100):
            for metric_index, metric in enumerate(("uci_pmi", "npmi", "umass")):
                role = (
                    "diagnostic"
                    if topic_role == "background" or metric == "uci_pmi"
                    else "confirmatory" if profile == 10 else "sensitivity"
                )
                standard_rows.append(
                    StandardCoherenceObservation(
                        topic_id,
                        topic_role,
                        profile,
                        metric,
                        role,
                        "maximize",
                        VALID,
                        None,
                        float(topic_index) + profile / 1000.0 + metric_index / 100.0,
                        profile * (profile - 1) // 2 if metric == "umass" else 10,
                    )
                )

    legacy_rows = []
    legacy_directions = {
        "semantic_l2": "minimize",
        "semantic_cos": "maximize",
        "semantic_var": "minimize",
        "published_toplen": "maximize",
        "topicnet_segment_toplen": "maximize",
    }
    for topic_index, topic_id in enumerate(TOPICS):
        topic_role = "specific" if topic_index < 20 else "background"
        for metric_index, (metric, direction) in enumerate(legacy_directions.items()):
            legacy_rows.append(
                LegacyCoherenceObservation(
                    "topic",
                    topic_id,
                    topic_role,
                    metric,
                    "confirmatory" if topic_role == "specific" else "diagnostic",
                    direction,
                    VALID,
                    None,
                    float(topic_index) + metric_index / 10.0,
                    3,
                )
            )
    legacy_rows.append(
        LegacyCoherenceObservation(
            "model", None, None, "focon", "confirmatory", "minimize",
            VALID, None, 0.6, 4,
        )
    )

    return {
        "validation_perplexity": ValidationPerplexityResult(
            VALID, None, 5.0, -2.0 * math.log(5.0), 2.0, 0, 2, 0.1, ("d-oov",)
        ),
        "topic_diversity": TopicDiversityResult(VALID, None, 0.3, 0.4, 0.5),
        "weighted": WeightedCoherenceResult(VALID, None, tuple(weighted_rows)),
        "cv": CvCoherenceResult(
            "intracoh-roder-cv-1",
            VALID,
            None,
            tuple(cv_rows),
            CvCoherenceAudit(110, 2, 1, 1, 3, 4, 4, 100),
        ),
        "standard": StandardCoherenceResult(
            "intracoh-standard-coherence-1",
            VALID,
            None,
            tuple(standard_rows),
            StandardCoherenceAudit(10, 2, 1, 1, 7, 14, 100),
        ),
        "legacy": LegacyCoherenceResult(
            "intracoh-legacy-coherence-1", VALID, None, tuple(legacy_rows)
        ),
    }


def test_model_scores_full_inventory_and_canonical_round_trip() -> None:
    """All 32 rows, ordered roster, raw directions, and reductions are exact."""

    result = aggregate_model_scores(**_inputs())

    expected = (
        ("standard_npmi_top10", "confirmatory", "maximize", 9.52),
        ("standard_umass_top10", "confirmatory", "maximize", 9.53),
        ("roder_cv_top10", "confirmatory", "maximize", 9.51),
        ("weighted_posterior_ppmi", "confirmatory", "maximize", 0.295),
        ("weighted_posterior_npmi", "confirmatory", "maximize", -0.005),
        ("legacy_semantic_l2", "confirmatory", "minimize", 9.5),
        ("legacy_semantic_cos", "confirmatory", "maximize", 9.6),
        ("legacy_semantic_var", "confirmatory", "minimize", 9.7),
        ("legacy_published_toplen", "confirmatory", "maximize", 9.8),
        ("legacy_topicnet_segment_toplen", "confirmatory", "maximize", 9.9),
        ("legacy_focon", "confirmatory", "minimize", 0.6),
        ("validation_perplexity", "secondary", "minimize", 5.0),
        ("topic_diversity_nearest_js", "secondary", "maximize", 0.3),
        ("weighted_phi_ppmi", "sensitivity", "maximize", 0.395),
        ("weighted_phi_npmi", "sensitivity", "maximize", 0.095),
        ("roder_cv_top20", "sensitivity", "maximize", 9.52),
        ("roder_cv_top50", "sensitivity", "maximize", 9.55),
        ("roder_cv_top100", "sensitivity", "maximize", 9.6),
        ("standard_npmi_top20", "sensitivity", "maximize", 9.53),
        ("standard_npmi_top50", "sensitivity", "maximize", 9.56),
        ("standard_npmi_top100", "sensitivity", "maximize", 9.61),
        ("standard_umass_top20", "sensitivity", "maximize", 9.54),
        ("standard_umass_top50", "sensitivity", "maximize", 9.57),
        ("standard_umass_top100", "sensitivity", "maximize", 9.62),
        ("topic_diversity_nearest_hellinger", "sensitivity", "maximize", 0.4),
        ("topic_diversity_all_pairs_js", "sensitivity", "maximize", 0.5),
        ("standard_uci_pmi_top10", "diagnostic", "maximize", 9.51),
        ("standard_uci_pmi_top20", "diagnostic", "maximize", 9.52),
        ("standard_uci_pmi_top50", "diagnostic", "maximize", 9.55),
        ("standard_uci_pmi_top100", "diagnostic", "maximize", 9.6),
        ("weighted_posterior_pmi", "diagnostic", "maximize", -0.305),
        ("weighted_phi_pmi", "diagnostic", "maximize", -0.205),
    )
    assert result.schema_version == "intracoh-model-score-1"
    assert (result.status, result.reason) == (VALID, None)
    assert result.confirmatory_metric_ids == CONFIRMATORY_METRIC_IDS
    assert tuple(row.metric_id for row in result.observations) == MODEL_SCORE_METRIC_IDS
    assert len(result.observations) == 32
    for row, (metric_id, role, direction, value) in zip(
        result.observations, expected, strict=True
    ):
        assert (row.metric_id, row.scientific_role, row.direction) == (
            metric_id,
            role,
            direction,
        )
        assert row.status == VALID
        assert row.reason is None
        assert row.value == pytest.approx(value)
        if row.valid_topic_count is None:
            assert row.available_topic_mean is None
            assert row.topic_denominator is None
        else:
            assert row.available_topic_mean == pytest.approx(value)
            assert (row.valid_topic_count, row.topic_denominator) == (20, 20)

    validated = validate_model_score_payload(result.to_dict())
    assert validated == result
    assert validated.canonical_bytes == result.canonical_bytes
    assert (
        validated.observations[0].canonical_bytes
        == result.observations[0].canonical_bytes
    )
    assert result.to_dict()["observations"][0]["value"] == pytest.approx(9.52)


def test_model_scores_fail_closed_and_preserve_topic_missingness() -> None:
    """Coverage, upstream identity/grid failures, and payload drift fail closed."""

    complete_inputs = _inputs()
    complete = aggregate_model_scores(**complete_inputs)
    complete_row = complete.observations[3]
    assert (complete_row.status, complete_row.valid_topic_count) == (VALID, 20)

    def with_missing(indices: set[int]) -> dict[str, object]:
        inputs = _inputs()
        weighted = inputs["weighted"]
        rows = tuple(
            replace(
                row,
                status=STRUCTURAL_MISSING,
                reason="zero_relevance",
                value=None,
                positive_weight_occurrence_pair_count=0,
                unordered_distinct_type_pair_count=0,
                effective_sample_size=None,
            )
            if row.topic_role == "specific"
            and row.relevance == "posterior"
            and int(row.topic_id[-2:]) in indices
            else row
            for row in weighted.observations
        )
        inputs["weighted"] = replace(weighted, observations=rows)
        return inputs

    nineteen = aggregate_model_scores(**with_missing({19})).observations[3]
    assert (
        nineteen.status,
        nineteen.reason,
        nineteen.value,
        nineteen.valid_topic_count,
        nineteen.topic_denominator,
    ) == (
        STRUCTURAL_MISSING,
        "incomplete_specific_topic_coverage",
        None,
        19,
        20,
    )
    assert nineteen.available_topic_mean == pytest.approx(0.29)
    zero = aggregate_model_scores(**with_missing(set(range(20)))).observations[3]
    assert (
        zero.status,
        zero.value,
        zero.available_topic_mean,
        zero.valid_topic_count,
        zero.topic_denominator,
    ) == (STRUCTURAL_MISSING, None, None, 0, 20)

    mixed_inputs = _inputs()
    mixed_weighted = mixed_inputs["weighted"]
    mixed_inputs["weighted"] = replace(
        mixed_weighted,
        observations=(
            replace(
                mixed_weighted.observations[0],
                status=STRUCTURAL_MISSING,
                reason="nonfinite_numerator",
                value=None,
                effective_sample_size=None,
            ),
        )
        + mixed_weighted.observations[1:],
    )
    aggregate_model_scores(**mixed_inputs)

    for reason, raw, normalizer, zero_words in (
        ("native_perplexity_has_zero_words", float("nan"), float("inf"), 1),
        ("native_perplexity_is_not_finite_positive", float("nan"), 1.0, 0),
        ("native_perplexity_is_not_finite_positive", 1.0, 0.0, 0),
        ("derived_perplexity_is_not_finite_positive", -1_000.0, 1.0, 0),
        ("derived_perplexity_is_not_finite_positive", 1_000.0, 1.0, 0),
    ):
        inputs = _inputs()
        inputs["validation_perplexity"] = ValidationPerplexityResult(
            STRUCTURAL_MISSING,
            reason,
            None,
            raw,
            normalizer,
            zero_words,
            2,
            0.1,
            ("d-oov",),
        )
        row = aggregate_model_scores(**inputs).observations[11]
        assert (row.status, row.reason, row.value) == (
            STRUCTURAL_MISSING,
            reason,
            None,
        )

    impossible_perplexities = (
        ValidationPerplexityResult(
            STRUCTURAL_MISSING,
            "native_perplexity_is_not_finite_positive",
            None,
            float("nan"),
            float("inf"),
            1,
            2,
            0.1,
            ("d-oov",),
        ),
        ValidationPerplexityResult(
            STRUCTURAL_MISSING,
            "native_perplexity_is_not_finite_positive",
            None,
            -2.0,
            1.0,
            0,
            2,
            0.1,
            ("d-oov",),
        ),
        ValidationPerplexityResult(
            STRUCTURAL_MISSING,
            "derived_perplexity_is_not_finite_positive",
            None,
            float("nan"),
            1.0,
            0,
            2,
            0.1,
            ("d-oov",),
        ),
        ValidationPerplexityResult(
            VALID, None, 1.0, -1_000.0, 1.0, 0, 2, 0.1, ("d-oov",)
        ),
    )
    for malformed in impossible_perplexities:
        inputs = _inputs()
        inputs["validation_perplexity"] = malformed
        with pytest.raises(ValueError):
            aggregate_model_scores(**inputs)

    invalid_upstream_inputs = []
    for field, replacement in (
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=(
                    replace(
                        _inputs()["weighted"].observations[0],
                        positive_weight_occurrence_pair_count=0,
                        unordered_distinct_type_pair_count=0,
                    ),
                )
                + _inputs()["weighted"].observations[1:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=(
                    replace(
                        _inputs()["weighted"].observations[0],
                        status=STRUCTURAL_MISSING,
                        reason="nonfinite_relevance",
                        value=None,
                        effective_sample_size=None,
                    ),
                )
                + _inputs()["weighted"].observations[1:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=tuple(
                    replace(
                        row,
                        positive_weight_occurrence_pair_count=6,
                    )
                    if index < 3
                    else row
                    for index, row in enumerate(_inputs()["weighted"].observations)
                ),
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=tuple(
                    replace(row, unordered_distinct_type_pair_count=5)
                    if index < 3
                    else row
                    for index, row in enumerate(_inputs()["weighted"].observations)
                ),
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=(
                    replace(
                        _inputs()["weighted"].observations[0],
                        effective_sample_size=4.0,
                    ),
                )
                + _inputs()["weighted"].observations[1:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=_inputs()["weighted"].observations[:1]
                + (replace(_inputs()["weighted"].observations[1], value=-0.1),)
                + _inputs()["weighted"].observations[2:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=_inputs()["weighted"].observations[:2]
                + (replace(_inputs()["weighted"].observations[2], value=1.1),)
                + _inputs()["weighted"].observations[3:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=(
                    replace(_inputs()["weighted"].observations[0], value=0.5),
                    replace(_inputs()["weighted"].observations[1], value=0.4),
                )
                + _inputs()["weighted"].observations[2:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=(
                    replace(
                        _inputs()["weighted"].observations[0],
                        positive_weight_occurrence_pair_count=6,
                    ),
                )
                + _inputs()["weighted"].observations[1:],
            ),
        ),
        (
            "weighted",
            replace(
                _inputs()["weighted"],
                observations=(
                    replace(
                        _inputs()["weighted"].observations[0],
                        status=STRUCTURAL_MISSING,
                        reason="zero_relevance",
                        value=None,
                        effective_sample_size=None,
                    ),
                )
                + _inputs()["weighted"].observations[1:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=(
                    replace(_inputs()["standard"].observations[0], support_count=1),
                )
                + _inputs()["standard"].observations[1:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=(
                    replace(
                        _inputs()["standard"].observations[0],
                        status=STRUCTURAL_MISSING,
                        reason="insufficient_valid_pairs",
                        value=None,
                        support_count=1,
                    ),
                    replace(
                        _inputs()["standard"].observations[1],
                        status=STRUCTURAL_MISSING,
                        reason="nonfinite_pair_score",
                        value=None,
                        support_count=1,
                    ),
                )
                + _inputs()["standard"].observations[2:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=(
                    replace(
                        _inputs()["standard"].observations[0],
                        status=STRUCTURAL_MISSING,
                        reason="insufficient_valid_pairs",
                        value=None,
                        support_count=1,
                    ),
                )
                + _inputs()["standard"].observations[1:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=(
                    replace(_inputs()["standard"].observations[0], support_count=9),
                )
                + _inputs()["standard"].observations[1:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=(
                    replace(
                        _inputs()["standard"].observations[0],
                        status=STRUCTURAL_MISSING,
                        reason="insufficient_valid_pairs",
                        value=None,
                        support_count=2,
                    ),
                )
                + _inputs()["standard"].observations[1:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=(
                    replace(
                        _inputs()["standard"].observations[0],
                        status=STRUCTURAL_MISSING,
                        reason="zero_earlier_document_count",
                        value=None,
                    ),
                )
                + _inputs()["standard"].observations[1:],
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                observations=_inputs()["standard"].observations[:2]
                + (
                    replace(_inputs()["standard"].observations[2], support_count=10),
                )
                + _inputs()["standard"].observations[3:],
            ),
        ),
        (
            "cv",
            replace(
                _inputs()["cv"],
                audit=CvCoherenceAudit(110, 2, 1, 1, 0, 1, 1, 100),
            ),
        ),
        (
            "cv",
            replace(
                _inputs()["cv"],
                audit=CvCoherenceAudit(110, 0, 0, 0, 1, 1, 1, 100),
            ),
        ),
        (
            "cv",
            replace(
                _inputs()["cv"],
                audit=CvCoherenceAudit(110, 2, 1, 1, 3, 4, 4, 99),
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                audit=StandardCoherenceAudit(10, 2, 1, 1, 7, 14, 99),
            ),
        ),
        (
            "standard",
            replace(
                _inputs()["standard"],
                audit=StandardCoherenceAudit(10, 1, 0, 1, 1, 2, 100),
            ),
        ),
    ):
        inputs = _inputs()
        inputs[field] = replacement
        invalid_upstream_inputs.append(inputs)
    for inputs in invalid_upstream_inputs:
        with pytest.raises(ValueError):
            aggregate_model_scores(**inputs)

    identity_inputs = _inputs()
    cv = identity_inputs["cv"]
    identity_inputs["cv"] = replace(
        cv,
        observations=tuple(
            replace(row, topic_id="drift") if index < 4 else row
            for index, row in enumerate(cv.observations)
        ),
    )
    with pytest.raises(ValueError, match="topic identity"):
        aggregate_model_scores(**identity_inputs)

    grid_inputs = _inputs()
    standard = grid_inputs["standard"]
    grid_inputs["standard"] = replace(
        standard,
        observations=(standard.observations[1], standard.observations[0])
        + standard.observations[2:],
    )
    with pytest.raises(ValueError, match="grid or metadata"):
        aggregate_model_scores(**grid_inputs)

    nonfinite_inputs = _inputs()
    standard = nonfinite_inputs["standard"]
    nonfinite_inputs["standard"] = replace(
        standard,
        observations=(replace(standard.observations[0], value=float("nan")),)
        + standard.observations[1:],
    )
    with pytest.raises(ValueError, match="finite float"):
        aggregate_model_scores(**nonfinite_inputs)

    invalid_inputs = _inputs()
    invalid_inputs["weighted"] = WeightedCoherenceResult(
        "INVALID", "trajectory_invalid", ()
    )
    with pytest.raises(ValueError, match="trajectory must be VALID"):
        aggregate_model_scores(**invalid_inputs)

    payload = complete.to_dict()
    mutations = []
    extra_key = deepcopy(payload)
    extra_key["extra"] = None
    mutations.append(extra_key)
    wrong_schema = deepcopy(payload)
    wrong_schema["schema_version"] = "intracoh-model-score-2"
    mutations.append(wrong_schema)
    wrong_roster = deepcopy(payload)
    wrong_roster["confirmatory_metric_ids"] = list(reversed(CONFIRMATORY_METRIC_IDS))
    mutations.append(wrong_roster)
    wrong_order = deepcopy(payload)
    wrong_order["observations"][0], wrong_order["observations"][1] = (
        wrong_order["observations"][1],
        wrong_order["observations"][0],
    )
    mutations.append(wrong_order)
    duplicate = deepcopy(payload)
    duplicate["observations"][1] = deepcopy(duplicate["observations"][0])
    mutations.append(duplicate)
    wrong_role = deepcopy(payload)
    wrong_role["observations"][0]["scientific_role"] = "sensitivity"
    mutations.append(wrong_role)
    wrong_direction = deepcopy(payload)
    wrong_direction["observations"][0]["direction"] = "minimize"
    mutations.append(wrong_direction)
    wrong_status = deepcopy(payload)
    wrong_status["observations"][0]["status"] = "INVALID"
    mutations.append(wrong_status)
    wrong_reason = deepcopy(payload)
    wrong_reason["observations"][0]["reason"] = "drift"
    mutations.append(wrong_reason)
    nonfinite_payload = deepcopy(payload)
    nonfinite_payload["observations"][0]["value"] = float("inf")
    mutations.append(nonfinite_payload)
    nonpositive_perplexity = deepcopy(payload)
    nonpositive_perplexity["observations"][11]["value"] = 0.0
    mutations.append(nonpositive_perplexity)
    for index, value in ((12, 1.1), (24, -0.1), (25, 1.1)):
        out_of_range_diversity = deepcopy(payload)
        out_of_range_diversity["observations"][index]["value"] = value
        mutations.append(out_of_range_diversity)
    cross_field = deepcopy(payload)
    cross_field["observations"][0]["valid_topic_count"] = 19
    mutations.append(cross_field)
    for index, value in ((3, -0.1), (4, 1.1), (13, -0.1), (14, -1.1)):
        invalid_weighted_domain = deepcopy(payload)
        invalid_weighted_domain["observations"][index]["value"] = value
        invalid_weighted_domain["observations"][index]["available_topic_mean"] = value
        mutations.append(invalid_weighted_domain)
    weighted_order = deepcopy(payload)
    for index, value in ((3, 0.4), (30, 0.5)):
        weighted_order["observations"][index]["value"] = value
        weighted_order["observations"][index]["available_topic_mean"] = value
    mutations.append(weighted_order)
    partial_diversity = deepcopy(payload)
    partial_diversity["observations"][12].update(
        status=STRUCTURAL_MISSING,
        reason="specific_phi_has_nonpositive_mass",
        value=None,
    )
    mutations.append(partial_diversity)
    inconsistent_diversity = deepcopy(payload)
    for index in (12, 24, 25):
        inconsistent_diversity["observations"][index].update(
            status=STRUCTURAL_MISSING,
            reason="specific_phi_has_nonpositive_mass",
            value=None,
        )
    inconsistent_diversity["observations"][25]["reason"] = (
        "specific_topic_distance_is_not_finite"
    )
    mutations.append(inconsistent_diversity)
    for mutation in mutations:
        with pytest.raises(ValueError):
            validate_model_score_payload(mutation)

    missing_diversity = deepcopy(payload)
    for index in (12, 24, 25):
        missing_diversity["observations"][index].update(
            status=STRUCTURAL_MISSING,
            reason="specific_phi_has_nonpositive_mass",
            value=None,
        )
    validate_model_score_payload(missing_diversity)
