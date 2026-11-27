"""Deterministic model-level integration of the Phase-B score families."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from .data_protocol import canonical_json_bytes
from .model_coherence import (
    CV_SCHEMA,
    LEGACY_COHERENCE_SCHEMA,
    STANDARD_COHERENCE_SCHEMA,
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
from .model_quality import TopicDiversityResult, ValidationPerplexityResult


MODEL_SCORE_SCHEMA = "intracoh-model-score-1"
VALID = "VALID"
STRUCTURAL_MISSING = "STRUCTURAL_MISSING"
TOPIC_DENOMINATOR = 20

CONFIRMATORY_METRIC_IDS = (
    "standard_npmi_top10",
    "standard_umass_top10",
    "roder_cv_top10",
    "weighted_posterior_ppmi",
    "weighted_posterior_npmi",
    "legacy_semantic_l2",
    "legacy_semantic_cos",
    "legacy_semantic_var",
    "legacy_published_toplen",
    "legacy_topicnet_segment_toplen",
    "legacy_focon",
)

_METRIC_SPECS = (
    ("standard_npmi_top10", "confirmatory", "maximize", "standard", (10, "npmi")),
    ("standard_umass_top10", "confirmatory", "maximize", "standard", (10, "umass")),
    ("roder_cv_top10", "confirmatory", "maximize", "cv", 10),
    (
        "weighted_posterior_ppmi", "confirmatory", "maximize",
        "weighted", ("posterior", "ppmi"),
    ),
    (
        "weighted_posterior_npmi", "confirmatory", "maximize",
        "weighted", ("posterior", "npmi"),
    ),
    ("legacy_semantic_l2", "confirmatory", "minimize", "legacy", "semantic_l2"),
    ("legacy_semantic_cos", "confirmatory", "maximize", "legacy", "semantic_cos"),
    ("legacy_semantic_var", "confirmatory", "minimize", "legacy", "semantic_var"),
    (
        "legacy_published_toplen", "confirmatory", "maximize",
        "legacy", "published_toplen",
    ),
    (
        "legacy_topicnet_segment_toplen", "confirmatory", "maximize",
        "legacy", "topicnet_segment_toplen",
    ),
    ("legacy_focon", "confirmatory", "minimize", "direct", "legacy_focon"),
    (
        "validation_perplexity", "secondary", "minimize",
        "direct", "validation_perplexity",
    ),
    ("topic_diversity_nearest_js", "secondary", "maximize", "direct", "nearest_js"),
    ("weighted_phi_ppmi", "sensitivity", "maximize", "weighted", ("phi", "ppmi")),
    ("weighted_phi_npmi", "sensitivity", "maximize", "weighted", ("phi", "npmi")),
    ("roder_cv_top20", "sensitivity", "maximize", "cv", 20),
    ("roder_cv_top50", "sensitivity", "maximize", "cv", 50),
    ("roder_cv_top100", "sensitivity", "maximize", "cv", 100),
    ("standard_npmi_top20", "sensitivity", "maximize", "standard", (20, "npmi")),
    ("standard_npmi_top50", "sensitivity", "maximize", "standard", (50, "npmi")),
    ("standard_npmi_top100", "sensitivity", "maximize", "standard", (100, "npmi")),
    ("standard_umass_top20", "sensitivity", "maximize", "standard", (20, "umass")),
    ("standard_umass_top50", "sensitivity", "maximize", "standard", (50, "umass")),
    ("standard_umass_top100", "sensitivity", "maximize", "standard", (100, "umass")),
    (
        "topic_diversity_nearest_hellinger", "sensitivity", "maximize",
        "direct", "nearest_hellinger",
    ),
    (
        "topic_diversity_all_pairs_js", "sensitivity", "maximize",
        "direct", "all_pairs_js",
    ),
    ("standard_uci_pmi_top10", "diagnostic", "maximize", "standard", (10, "uci_pmi")),
    ("standard_uci_pmi_top20", "diagnostic", "maximize", "standard", (20, "uci_pmi")),
    ("standard_uci_pmi_top50", "diagnostic", "maximize", "standard", (50, "uci_pmi")),
    ("standard_uci_pmi_top100", "diagnostic", "maximize", "standard", (100, "uci_pmi")),
    (
        "weighted_posterior_pmi", "diagnostic", "maximize",
        "weighted", ("posterior", "pmi"),
    ),
    ("weighted_phi_pmi", "diagnostic", "maximize", "weighted", ("phi", "pmi")),
)

MODEL_SCORE_METRIC_IDS = tuple(spec[0] for spec in _METRIC_SPECS)

_PERPLEXITY_MISSING_REASONS = {
    "native_perplexity_has_zero_words",
    "native_perplexity_is_not_finite_positive",
    "derived_perplexity_is_not_finite_positive",
}
_DIVERSITY_MISSING_REASONS = {
    "specific_phi_is_not_finite_nonnegative",
    "specific_phi_has_nonpositive_mass",
    "specific_topic_distance_is_not_finite",
}
_DIRECT_MISSING_REASONS = {
    "legacy_focon": {"no_eligible_units"},
    "validation_perplexity": _PERPLEXITY_MISSING_REASONS,
    "topic_diversity_nearest_js": _DIVERSITY_MISSING_REASONS,
    "topic_diversity_nearest_hellinger": _DIVERSITY_MISSING_REASONS,
    "topic_diversity_all_pairs_js": _DIVERSITY_MISSING_REASONS,
}


@dataclass(frozen=True, slots=True)
class ModelScoreObservation:
    """One canonical model-level score and optional specific-topic coverage."""

    metric_id: str
    scientific_role: str
    direction: str
    status: str
    reason: str | None
    value: float | None
    available_topic_mean: float | None
    valid_topic_count: int | None
    topic_denominator: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            "available_topic_mean": self.available_topic_mean,
            "direction": self.direction,
            "metric_id": self.metric_id,
            "reason": self.reason,
            "scientific_role": self.scientific_role,
            "status": self.status,
            "topic_denominator": self.topic_denominator,
            "valid_topic_count": self.valid_topic_count,
            "value": self.value,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True)
class ModelScoreResult:
    """Complete ordered inventory of the thirty-two model-level scores."""

    schema_version: str
    status: str
    reason: str | None
    confirmatory_metric_ids: tuple[str, ...]
    observations: tuple[ModelScoreObservation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "confirmatory_metric_ids", tuple(self.confirmatory_metric_ids)
        )
        object.__setattr__(self, "observations", tuple(self.observations))
        if any(type(row) is not ModelScoreObservation for row in self.observations):
            raise TypeError("observations must contain ModelScoreObservation values")

    def to_dict(self) -> dict[str, object]:
        return {
            "confirmatory_metric_ids": list(self.confirmatory_metric_ids),
            "observations": [row.to_dict() for row in self.observations],
            "reason": self.reason,
            "schema_version": self.schema_version,
            "status": self.status,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


def aggregate_model_scores(
    validation_perplexity: ValidationPerplexityResult,
    topic_diversity: TopicDiversityResult,
    weighted: WeightedCoherenceResult,
    cv: CvCoherenceResult,
    standard: StandardCoherenceResult,
    legacy: LegacyCoherenceResult,
) -> ModelScoreResult:
    """Validate and reduce exact D-139--143 results to model-level scores."""

    perplexity = _validate_perplexity(validation_perplexity)
    diversity = _validate_diversity(topic_diversity)
    weighted_topics, weighted_values = _validate_weighted(weighted)
    cv_topics, cv_values = _validate_cv(cv)
    standard_topics, standard_values = _validate_standard(standard)
    legacy_topics, legacy_values, focon = _validate_legacy(legacy)
    if not (
        weighted_topics == cv_topics == standard_topics == legacy_topics
    ):
        raise ValueError("ordered topic identity differs across score families")

    sources = {
        "weighted": weighted_values,
        "cv": cv_values,
        "standard": standard_values,
        "legacy": legacy_values,
        "direct": {
            "legacy_focon": focon,
            "validation_perplexity": perplexity,
            **diversity,
        },
    }

    observations = tuple(
        _direct_score(metric_id, role, direction, sources[family][variant])
        if family == "direct"
        else _topic_score(metric_id, role, direction, sources[family][variant])
        for metric_id, role, direction, family, variant in _METRIC_SPECS
    )
    return ModelScoreResult(
        MODEL_SCORE_SCHEMA,
        VALID,
        None,
        CONFIRMATORY_METRIC_IDS,
        observations,
    )


def validate_model_score_payload(value: Mapping[str, object]) -> ModelScoreResult:
    """Independently validate one serialized canonical MODEL_SCORE payload."""

    root = _object(
        value,
        {
            "confirmatory_metric_ids",
            "observations",
            "reason",
            "schema_version",
            "status",
        },
        "model score payload",
    )
    if root["schema_version"] != MODEL_SCORE_SCHEMA:
        raise ValueError("unsupported model-score schema")
    if root["status"] != VALID or root["reason"] is not None:
        raise ValueError("model-score result status or reason differs")
    confirmatory = _string_array(
        root["confirmatory_metric_ids"], "confirmatory_metric_ids"
    )
    if confirmatory != CONFIRMATORY_METRIC_IDS:
        raise ValueError("confirmatory metric roster differs")
    raw_observations = _array(root["observations"], "observations")
    if len(raw_observations) != len(_METRIC_SPECS):
        raise ValueError("model-score observation inventory differs")

    observations: list[ModelScoreObservation] = []
    for index, (spec, raw) in enumerate(
        zip(_METRIC_SPECS, raw_observations, strict=True)
    ):
        expected_id, expected_role, expected_direction, family, _ = spec
        row = _object(
            raw,
            {
                "available_topic_mean",
                "direction",
                "metric_id",
                "reason",
                "scientific_role",
                "status",
                "topic_denominator",
                "valid_topic_count",
                "value",
            },
            f"observations[{index}]",
        )
        if (
            row["metric_id"] != expected_id
            or row["scientific_role"] != expected_role
            or row["direction"] != expected_direction
        ):
            raise ValueError(
                "model-score observation identity, role, or direction differs"
            )
        status = row["status"]
        reason = row["reason"]
        score = _optional_finite_float(row["value"], "value")
        mean = _optional_finite_float(
            row["available_topic_mean"], "available_topic_mean"
        )
        count = row["valid_topic_count"]
        denominator = row["topic_denominator"]
        if family == "direct":
            if mean is not None or count is not None or denominator is not None:
                raise ValueError("direct model score must not carry topic coverage")
            _validate_output_status(status, reason, score, direct=True)
            if (
                status == STRUCTURAL_MISSING
                and reason not in _DIRECT_MISSING_REASONS[expected_id]
            ):
                raise ValueError("direct model score reason differs")
            if status == VALID and expected_id == "validation_perplexity":
                _positive_float(score, "validation perplexity")
            if status == VALID and expected_id.startswith("topic_diversity_"):
                _bounded_distance(score, "topic diversity")
        else:
            if type(count) is not int or not 0 <= count <= TOPIC_DENOMINATOR:
                raise ValueError("valid_topic_count must be an integer from 0 to 20")
            if denominator != TOPIC_DENOMINATOR or type(denominator) is not int:
                raise ValueError("topic_denominator must be exactly 20")
            if (count == 0) != (mean is None):
                raise ValueError("available_topic_mean differs from topic coverage")
            if count == TOPIC_DENOMINATOR:
                if status != VALID or reason is not None or score != mean:
                    raise ValueError("complete topic aggregate fields differ")
            elif (
                status != STRUCTURAL_MISSING
                or reason != "incomplete_specific_topic_coverage"
                or score is not None
            ):
                raise ValueError("incomplete topic aggregate fields differ")
            if expected_id.startswith("weighted_"):
                for weighted_value in (score, mean):
                    if weighted_value is None:
                        continue
                    if "_ppmi" in expected_id and weighted_value < 0.0:
                        raise ValueError("weighted PPMI must be non-negative")
                    if "_npmi" in expected_id and not -1.0 <= weighted_value <= 1.0:
                        raise ValueError("weighted NPMI must be in [-1, 1]")
        observations.append(
            ModelScoreObservation(
                expected_id,
                expected_role,
                expected_direction,
                status,  # type: ignore[arg-type]
                reason,  # type: ignore[arg-type]
                score,
                mean,
                count,  # type: ignore[arg-type]
                denominator,  # type: ignore[arg-type]
            )
        )
    by_metric = {row.metric_id: row for row in observations}
    diversity_state = {
        (by_metric[metric_id].status, by_metric[metric_id].reason)
        for metric_id in (
            "topic_diversity_nearest_js",
            "topic_diversity_nearest_hellinger",
            "topic_diversity_all_pairs_js",
        )
    }
    if len(diversity_state) != 1:
        raise ValueError("topic-diversity status or reason differs across metrics")
    for relevance in ("posterior", "phi"):
        pmi = by_metric[f"weighted_{relevance}_pmi"]
        ppmi = by_metric[f"weighted_{relevance}_ppmi"]
        if (
            pmi.status == VALID
            and ppmi.status == VALID
            and ppmi.value < pmi.value  # type: ignore[operator]
        ):
            raise ValueError("weighted PPMI must not be below weighted PMI")
    return ModelScoreResult(
        MODEL_SCORE_SCHEMA, VALID, None, confirmatory, tuple(observations)
    )


def _topic_score(
    metric_id: str,
    role: str,
    direction: str,
    rows: Sequence[tuple[str, str | None, float | None]],
) -> ModelScoreObservation:
    values = [value for status, _, value in rows if status == VALID]
    count = len(values)
    mean = math.fsum(values) / count if count else None  # type: ignore[arg-type]
    complete = count == TOPIC_DENOMINATOR
    return ModelScoreObservation(
        metric_id=metric_id,
        scientific_role=role,
        direction=direction,
        status=VALID if complete else STRUCTURAL_MISSING,
        reason=None if complete else "incomplete_specific_topic_coverage",
        value=mean if complete else None,
        available_topic_mean=mean,
        valid_topic_count=count,
        topic_denominator=TOPIC_DENOMINATOR,
    )


def _direct_score(
    metric_id: str,
    role: str,
    direction: str,
    source: tuple[str, str | None, float | None],
) -> ModelScoreObservation:
    status, reason, score = source
    return ModelScoreObservation(
        metric_id,
        role,
        direction,
        status,
        reason,
        score,
        None,
        None,
        None,
    )


def _validate_perplexity(
    result: ValidationPerplexityResult,
) -> tuple[str, str | None, float | None]:
    if type(result) is not ValidationPerplexityResult:
        raise TypeError("validation_perplexity must be ValidationPerplexityResult")
    _nonnegative_int(result.oov_occurrence_count, "oov_occurrence_count")
    rate = _finite_float(result.oov_occurrence_rate, "oov_occurrence_rate")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("oov_occurrence_rate must be in [0, 1]")
    if type(result.zero_iv_document_ids) is not tuple or any(
        not isinstance(item, str) or not item
        for item in result.zero_iv_document_ids
    ) or len(set(result.zero_iv_document_ids)) != len(result.zero_iv_document_ids):
        raise ValueError("zero_iv_document_ids must be unique non-empty strings")
    _validate_source_status(
        result.status,
        result.reason,
        result.perplexity,
        _PERPLEXITY_MISSING_REASONS,
    )
    raw = _optional_finite_float(result.raw, "raw")
    normalizer = _optional_finite_float(result.normalizer, "normalizer")
    zero_words = _nonnegative_int(result.zero_words, "zero_words")
    derived: float | None = None
    if zero_words > 0:
        expected_status = STRUCTURAL_MISSING
        expected_reason = "native_perplexity_has_zero_words"
    elif raw is None or normalizer is None or normalizer <= 0.0:
        expected_status = STRUCTURAL_MISSING
        expected_reason = "native_perplexity_is_not_finite_positive"
    else:
        try:
            derived = math.exp(-raw / normalizer)
        except OverflowError:
            derived = None
        if derived is None or not math.isfinite(derived) or derived <= 0.0:
            expected_status = STRUCTURAL_MISSING
            expected_reason = "derived_perplexity_is_not_finite_positive"
        else:
            expected_status = VALID
            expected_reason = None
    if (result.status, result.reason) != (expected_status, expected_reason):
        raise ValueError("perplexity status or reason differs from native evidence")
    if result.status == VALID:
        perplexity = _positive_float(result.perplexity, "perplexity")
        derived_perplexity = _positive_float(derived, "derived perplexity")
        if not math.isclose(
            perplexity, derived_perplexity, rel_tol=1e-7, abs_tol=0.0
        ):
            raise ValueError("perplexity differs from raw/normalizer")
    return result.status, result.reason, result.perplexity


def _validate_diversity(
    result: TopicDiversityResult,
) -> dict[str, tuple[str, str | None, float | None]]:
    if type(result) is not TopicDiversityResult:
        raise TypeError("topic_diversity must be TopicDiversityResult")
    values = (
        result.nearest_topic_js_mean,
        result.nearest_topic_hellinger_mean,
        result.all_pairs_js_mean,
    )
    _validate_source_status(
        result.status,
        result.reason,
        values[0],
        _DIVERSITY_MISSING_REASONS,
    )
    if result.status == VALID:
        checked = tuple(_bounded_distance(item, "diversity") for item in values)
    else:
        if any(item is not None for item in values):
            raise ValueError("missing diversity result must not carry values")
        checked = (None, None, None)
    return {
        "nearest_js": (result.status, result.reason, checked[0]),
        "nearest_hellinger": (result.status, result.reason, checked[1]),
        "all_pairs_js": (result.status, result.reason, checked[2]),
    }


def _validate_weighted(
    result: WeightedCoherenceResult,
) -> tuple[
    tuple[tuple[str, str], ...],
    dict[tuple[str, str], tuple[tuple[str, str | None, float | None], ...]],
]:
    if type(result) is not WeightedCoherenceResult:
        raise TypeError("weighted must be WeightedCoherenceResult")
    _valid_trajectory(result.status, result.reason, "weighted")
    variants = tuple(
        (relevance, association)
        for relevance in ("posterior", "phi")
        for association in ("pmi", "ppmi", "npmi")
    )
    topics, values = _collect_topic_values(
        result.observations,
        variants,
        WeightedCoherenceObservation,
        "weighted",
        _validate_weighted_row,
    )
    for topic_start in range(0, len(result.observations), len(variants)):
        relevance_rows = (
            result.observations[topic_start : topic_start + 3],
            result.observations[topic_start + 3 : topic_start + 6],
        )
        for rows in relevance_rows:
            evidence = {
                (
                    row.positive_weight_occurrence_pair_count,
                    row.unordered_distinct_type_pair_count,
                )
                for row in rows
            }
            if len(evidence) != 1:
                raise ValueError(
                    "weighted support evidence differs across associations"
                )
            effective_sample_sizes = {
                row.effective_sample_size
                for row in rows
                if row.effective_sample_size is not None
            }
            if len(effective_sample_sizes) > 1:
                raise ValueError(
                    "weighted effective sample size differs across associations"
                )
            reasons = {row.reason for row in rows if row.reason is not None}
            if "zero_relevance" in reasons and any(
                row.reason != "zero_relevance" for row in rows
            ):
                raise ValueError("zero relevance must affect all associations")
            for shared_reason in (
                "nonfinite_relevance",
                "nonfinite_effective_sample_size",
            ):
                if shared_reason in reasons and (
                    any(row.status == VALID for row in rows)
                    or reasons - {"nonfinite_numerator", shared_reason}
                ):
                    raise ValueError(
                        "shared weighted missingness differs across associations"
                    )
            pmi, ppmi, npmi = rows
            if ppmi.status == VALID and ppmi.value < 0.0:
                raise ValueError("weighted PPMI must be non-negative")
            if npmi.status == VALID and not -1.0 <= npmi.value <= 1.0:
                raise ValueError("weighted NPMI must be in [-1, 1]")
            if (
                pmi.status == VALID
                and ppmi.status == VALID
                and ppmi.value < pmi.value
            ):
                raise ValueError("weighted PPMI must not be below weighted PMI")
        posterior, phi = relevance_rows
        if (
            posterior[0].positive_weight_occurrence_pair_count
            > phi[0].positive_weight_occurrence_pair_count
            or posterior[0].unordered_distinct_type_pair_count
            > phi[0].unordered_distinct_type_pair_count
        ):
            raise ValueError("posterior weighted support exceeds Phi support")
    return topics, values


def _validate_cv(
    result: CvCoherenceResult,
) -> tuple[
    tuple[tuple[str, str], ...],
    dict[int, tuple[tuple[str, str | None, float | None], ...]],
]:
    if type(result) is not CvCoherenceResult:
        raise TypeError("cv must be CvCoherenceResult")
    if result.schema_version != CV_SCHEMA:
        raise ValueError("C_v schema differs")
    _valid_trajectory(result.status, result.reason, "C_v")
    _validate_cv_audit(result.audit)
    profiles = (10, 20, 50, 100)
    topics, values = _collect_topic_values(
        result.observations,
        profiles,
        CvCoherenceObservation,
        "C_v",
        _validate_cv_row,
    )
    return topics, values


def _validate_standard(
    result: StandardCoherenceResult,
) -> tuple[
    tuple[tuple[str, str], ...],
    dict[tuple[int, str], tuple[tuple[str, str | None, float | None], ...]],
]:
    if type(result) is not StandardCoherenceResult:
        raise TypeError("standard must be StandardCoherenceResult")
    if result.schema_version != STANDARD_COHERENCE_SCHEMA:
        raise ValueError("standard-coherence schema differs")
    _valid_trajectory(result.status, result.reason, "standard coherence")
    _validate_standard_audit(result.audit)
    variants = tuple(
        (profile, metric)
        for profile in (10, 20, 50, 100)
        for metric in ("uci_pmi", "npmi", "umass")
    )
    topics, values = _collect_topic_values(
        result.observations,
        variants,
        StandardCoherenceObservation,
        "standard coherence",
        _validate_standard_row,
    )
    for topic_start in range(0, len(result.observations), len(variants)):
        for profile_start in range(topic_start, topic_start + len(variants), 3):
            uci_pmi, npmi = result.observations[profile_start : profile_start + 2]
            if (
                uci_pmi.status,
                uci_pmi.reason,
                uci_pmi.support_count,
            ) != (
                npmi.status,
                npmi.reason,
                npmi.support_count,
            ):
                raise ValueError("UCI-PMI and NPMI outcome evidence differs")
    return topics, values


def _validate_legacy(
    result: LegacyCoherenceResult,
) -> tuple[
    tuple[tuple[str, str], ...],
    dict[str, tuple[tuple[str, str | None, float | None], ...]],
    tuple[str, str | None, float | None],
]:
    if type(result) is not LegacyCoherenceResult:
        raise TypeError("legacy must be LegacyCoherenceResult")
    if result.schema_version != LEGACY_COHERENCE_SCHEMA:
        raise ValueError("legacy-coherence schema differs")
    _valid_trajectory(result.status, result.reason, "legacy coherence")
    metrics = (
        "semantic_l2",
        "semantic_cos",
        "semantic_var",
        "published_toplen",
        "topicnet_segment_toplen",
    )
    if (
        not result.observations
        or type(result.observations[-1]) is not LegacyCoherenceObservation
    ):
        raise ValueError("legacy observation inventory differs")
    focon = result.observations[-1]
    topic_rows = result.observations[:-1]
    topics, collected = _collect_topic_values(
        topic_rows,
        metrics,
        LegacyCoherenceObservation,
        "legacy coherence",
        _validate_legacy_row,
    )
    if (
        focon.level != "model"
        or focon.topic_id is not None
        or focon.topic_role is not None
        or focon.metric != "focon"
        or focon.scientific_role != "confirmatory"
        or focon.direction != "minimize"
    ):
        raise ValueError("FoCon observation metadata differs")
    _validate_source_status(
        focon.status, focon.reason, focon.value, {"no_eligible_units"}
    )
    _nonnegative_int(focon.support_count, "support_count")
    if (focon.status == VALID) != (focon.support_count > 0):
        raise ValueError("FoCon support_count differs from status")
    return (
        topics,
        collected,
        (focon.status, focon.reason, focon.value),
    )


def _collect_topic_values(
    observations: object,
    variants: tuple[object, ...],
    expected_type: type[object],
    family: str,
    validate_row: Callable[[Any, str, str, Any], None],
) -> tuple[
    tuple[tuple[str, str], ...],
    dict[object, tuple[tuple[str, str | None, float | None], ...]],
]:
    topics, chunks = _topic_chunks(
        observations, len(variants), expected_type, family
    )
    collected: dict[
        object, list[tuple[str, str | None, float | None]]
    ] = {variant: [] for variant in variants}
    for (topic_id, topic_role), chunk in zip(topics, chunks, strict=True):
        for row, variant in zip(chunk, variants, strict=True):
            validate_row(row, topic_id, topic_role, variant)
            if topic_role == "specific":
                collected[variant].append((row.status, row.reason, row.value))
    return topics, {key: tuple(rows) for key, rows in collected.items()}


def _validate_weighted_row(
    row: Any, topic_id: str, topic_role: str, variant: Any
) -> None:
    relevance, association = variant
    if (
        row.topic_id != topic_id
        or row.topic_role != topic_role
        or row.relevance != relevance
        or row.association != association
        or row.scientific_role
        != _weighted_role(topic_role, relevance, association)
        or row.direction != "maximize"
    ):
        raise ValueError("weighted observation grid or metadata differs")
    _validate_source_status(
        row.status,
        row.reason,
        row.value,
        {
            "nonfinite_numerator",
            "zero_relevance",
            "nonfinite_relevance",
            "nonfinite_effective_sample_size",
            "nonfinite_derived_value",
        },
    )
    positive_count = _nonnegative_int(
        row.positive_weight_occurrence_pair_count,
        "positive_weight_occurrence_pair_count",
    )
    distinct_count = _nonnegative_int(
        row.unordered_distinct_type_pair_count,
        "unordered_distinct_type_pair_count",
    )
    if distinct_count > positive_count or (positive_count == 0) != (
        distinct_count == 0
    ):
        raise ValueError("weighted occurrence and distinct support differ")
    if positive_count == 0:
        if row.status == VALID or row.reason not in {
            "zero_relevance",
            "nonfinite_numerator",
        }:
            raise ValueError("weighted status differs from zero support")
    elif row.reason == "zero_relevance":
        raise ValueError("zero-relevance observation must have zero support")
    if row.status == VALID:
        _positive_float(row.effective_sample_size, "effective_sample_size")
    elif row.effective_sample_size is not None:
        raise ValueError("missing weighted observation must not carry ESS")


def _validate_cv_row(
    row: Any, topic_id: str, topic_role: str, variant: Any
) -> None:
    profile = variant
    expected_role = (
        "diagnostic"
        if topic_role == "background"
        else "confirmatory" if profile == 10 else "sensitivity"
    )
    if (
        row.topic_id != topic_id
        or row.topic_role != topic_role
        or row.profile_size != profile
        or row.scientific_role != expected_role
        or row.direction != "maximize"
    ):
        raise ValueError("C_v observation grid or metadata differs")
    _validate_source_status(
        row.status,
        row.reason,
        row.value,
        {
            "nonfinite_context_vector",
            "zero_or_nonfinite_set_vector",
            "zero_or_nonfinite_context_vector",
            "nonfinite_cosine",
            "nonfinite_cv",
        },
    )


def _validate_standard_row(
    row: Any, topic_id: str, topic_role: str, variant: Any
) -> None:
    profile, metric = variant
    pair_count = profile * (profile - 1) // 2
    expected_role = (
        "diagnostic"
        if topic_role == "background" or metric == "uci_pmi"
        else "confirmatory" if profile == 10 else "sensitivity"
    )
    if (
        row.topic_id != topic_id
        or row.topic_role != topic_role
        or row.profile_size != profile
        or row.metric != metric
        or row.scientific_role != expected_role
        or row.direction != "maximize"
    ):
        raise ValueError("standard-coherence observation grid or metadata differs")
    missing_reasons = (
        {
            "undefined_pair_probability",
            "nonfinite_pair_score",
            "insufficient_valid_pairs",
            "nonfinite_metric",
        }
        if metric in {"uci_pmi", "npmi"}
        else {
            "zero_earlier_document_count",
            "nonfinite_umass_term",
            "nonfinite_metric",
        }
    )
    _validate_source_status(row.status, row.reason, row.value, missing_reasons)
    support_count = _nonnegative_int(row.support_count, "support_count")
    if support_count > pair_count:
        raise ValueError("standard-coherence support exceeds profile pair count")
    if metric in {"uci_pmi", "npmi"}:
        if row.status == VALID and support_count < 2:
            raise ValueError("valid standard pair score requires two pairs")
        if row.reason == "insufficient_valid_pairs" and support_count >= 2:
            raise ValueError("insufficient-pair reason differs from support")
        if row.reason == "nonfinite_metric" and support_count < 2:
            raise ValueError("nonfinite standard metric support differs")
    else:
        if row.status == VALID and support_count != pair_count:
            raise ValueError("valid UMass support differs from profile pair count")
        if row.reason in {
            "zero_earlier_document_count",
            "nonfinite_umass_term",
        } and support_count >= pair_count:
            raise ValueError("UMass missing reason differs from support")
        if row.reason == "nonfinite_metric" and support_count != pair_count:
            raise ValueError("nonfinite UMass metric support differs")


def _validate_legacy_row(
    row: Any, topic_id: str, topic_role: str, variant: Any
) -> None:
    directions = {
        "semantic_l2": "minimize",
        "semantic_cos": "maximize",
        "semantic_var": "minimize",
        "published_toplen": "maximize",
        "topicnet_segment_toplen": "maximize",
    }
    if (
        row.level != "topic"
        or row.topic_id != topic_id
        or row.topic_role != topic_role
        or row.metric != variant
        or row.scientific_role
        != ("confirmatory" if topic_role == "specific" else "diagnostic")
        or row.direction != directions[variant]
    ):
        raise ValueError("legacy observation grid or metadata differs")
    _validate_source_status(
        row.status, row.reason, row.value, {"no_eligible_units"}
    )
    _nonnegative_int(row.support_count, "support_count")
    if (row.status == VALID) != (row.support_count > 0):
        raise ValueError("legacy support_count differs from status")


def _topic_chunks(
    observations: object,
    width: int,
    expected_type: type[object],
    family: str,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[object, ...], ...]]:
    if type(observations) is not tuple or any(
        type(row) is not expected_type for row in observations
    ):
        raise TypeError(f"{family} observations have the wrong exact type")
    if len(observations) not in (
        TOPIC_DENOMINATOR * width,
        (TOPIC_DENOMINATOR + 1) * width,
    ):
        raise ValueError(f"{family} observation inventory differs")
    chunks = tuple(
        observations[index : index + width]
        for index in range(0, len(observations), width)
    )
    topics: list[tuple[str, str]] = []
    for index, chunk in enumerate(chunks):
        first = chunk[0]
        topic_id = first.topic_id
        topic_role = first.topic_role
        expected_role = "specific" if index < TOPIC_DENOMINATOR else "background"
        if (
            not isinstance(topic_id, str)
            or not topic_id
            or topic_role != expected_role
        ):
            raise ValueError(f"{family} topic identity or role differs")
        topics.append((topic_id, topic_role))
    if len({topic_id for topic_id, _ in topics}) != len(topics):
        raise ValueError(f"{family} topic IDs must be unique")
    return tuple(topics), chunks


def _validate_cv_audit(value: object) -> None:
    if type(value) is not CvCoherenceAudit or value.window_size != 110:
        raise ValueError("C_v audit schema differs")
    for name in (
        "fit_document_count",
        "short_document_count",
        "virtual_document_count",
        "sliding_window_count",
        "probability_denominator",
        "segment_count",
        "relevant_vocabulary_size",
    ):
        _nonnegative_int(getattr(value, name), name)
    if value.probability_denominator != value.segment_count:
        raise ValueError("C_v audit denominator differs from segment count")
    if value.virtual_document_count != value.short_document_count:
        raise ValueError("C_v virtual-document count differs from short documents")
    if value.segment_count != (
        value.virtual_document_count + value.sliding_window_count
    ):
        raise ValueError("C_v segment count differs from window counts")
    if value.short_document_count > value.fit_document_count or (
        value.sliding_window_count
        < value.fit_document_count - value.short_document_count
    ):
        raise ValueError("C_v fit-document count differs from window counts")
    if (
        value.sliding_window_count > 0
        and value.fit_document_count == value.short_document_count
    ):
        raise ValueError("C_v sliding windows require a long fit document")
    if value.relevant_vocabulary_size < 100:
        raise ValueError("C_v relevant vocabulary must contain at least 100 tokens")


def _validate_standard_audit(value: object) -> None:
    if type(value) is not StandardCoherenceAudit or value.window_size != 10:
        raise ValueError("standard-coherence audit schema differs")
    for name in (
        "fit_document_count",
        "eligible_document_count",
        "short_document_count",
        "eligible_occurrence_pair_count",
        "probability_denominator",
        "relevant_vocabulary_size",
    ):
        _nonnegative_int(getattr(value, name), name)
    if value.probability_denominator != 2 * value.eligible_occurrence_pair_count:
        raise ValueError("standard-coherence audit denominator differs")
    if value.fit_document_count != (
        value.eligible_document_count + value.short_document_count
    ):
        raise ValueError("standard-coherence document counts differ")
    if (
        value.eligible_occurrence_pair_count > 0
        and value.eligible_document_count == 0
    ):
        raise ValueError("standard-coherence pairs require an eligible document")
    if value.relevant_vocabulary_size < 100:
        raise ValueError(
            "standard-coherence relevant vocabulary must contain at least 100 tokens"
        )


def _weighted_role(topic_role: str, relevance: str, association: str) -> str:
    if topic_role == "background" or association == "pmi":
        return "diagnostic"
    return "confirmatory" if relevance == "posterior" else "sensitivity"


def _valid_trajectory(status: object, reason: object, family: str) -> None:
    if status != VALID or reason is not None:
        raise ValueError(f"{family} trajectory must be VALID")


def _validate_source_status(
    status: object,
    reason: object,
    value: object,
    allowed_missing_reasons: set[str] | None,
) -> None:
    if status == VALID:
        if reason is not None:
            raise ValueError("VALID source observation must have null reason")
        _finite_float(value, "source observation value")
        return
    if status != STRUCTURAL_MISSING:
        raise ValueError("source observation status is not canonical")
    if not isinstance(reason, str) or not reason:
        raise ValueError("missing source observation must have a reason")
    if allowed_missing_reasons is not None and reason not in allowed_missing_reasons:
        raise ValueError("source observation reason is not canonical")
    if value is not None:
        raise ValueError("missing source observation must have null value")


def _validate_output_status(
    status: object, reason: object, value: float | None, *, direct: bool
) -> None:
    if status == VALID:
        if reason is not None or value is None:
            raise ValueError("VALID model score fields differ")
    elif status == STRUCTURAL_MISSING:
        if not direct or not isinstance(reason, str) or not reason or value is not None:
            raise ValueError("STRUCTURAL_MISSING model score fields differ")
    else:
        raise ValueError("model score status is not canonical")


def _object(value: object, keys: set[str], name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{name} keys do not match schema")
    if any(type(key) is not str for key in value):
        raise ValueError(f"{name} keys must be strings")
    return value


def _array(value: object, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array")
    return tuple(value)


def _string_array(value: object, name: str) -> tuple[str, ...]:
    result = _array(value, name)
    if any(type(item) is not str or not item for item in result):
        raise ValueError(f"{name} must contain non-empty strings")
    return result  # type: ignore[return-value]


def _float(value: object, name: str) -> float:
    if type(value) is not float:
        raise ValueError(f"{name} must be a float")
    return value


def _finite_float(value: object, name: str) -> float:
    result = _float(value, name)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite float")
    return result


def _optional_finite_float(value: object, name: str) -> float | None:
    return None if value is None else _finite_float(value, name)


def _positive_float(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _bounded_distance(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value
