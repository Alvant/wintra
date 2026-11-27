"""Canonical primary D-120/D-121 statistical integration."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
import math
import zlib

import numpy as np
from scipy.stats import rankdata, spearmanr

from .chain_scores import (
    CHAIN_SCORE_SCHEMA,
    METHOD_UNAVAILABLE,
    STRUCTURAL_MISSING as CHAIN_STRUCTURAL_MISSING,
    ChainScoreResult,
    VALID as CHAIN_VALID,
    _aggregates as _chain_aggregates,
    _payload_contribution,
    _payload_topic,
)
from .data_protocol import canonical_json_bytes
from .method_contract import CANDIDATE_IDS, SEEDS
from .model_scores import (
    CONFIRMATORY_METRIC_IDS,
    MODEL_SCORE_METRIC_IDS,
    ModelScoreResult,
    VALID as MODEL_VALID,
    validate_model_score_payload,
)
from .model_quality import (
    STRUCTURAL_MISSING as QUALITY_STRUCTURAL_MISSING,
    ValidationPerplexityResult,
    VALID as QUALITY_VALID,
)
from .min_kl_scores import (
    ACCEPTED_GOOD_ROLE,
    MIN_KL_SCORE_SCHEMA,
    SMOOTHING_EPSILON,
    STRUCTURAL_MISSING as MIN_KL_STRUCTURAL_MISSING,
    VALID as MIN_KL_VALID,
    MinKLScoreResult,
)
from .reference_chains import SUCCEEDED, TIE_TOLERANCE


PRIMARY_STATISTICS_SCHEMA = "intracoh-primary-statistics-1"
PRIMARY_DATASET_IDS = ("postnauka", "20ng", "wikigood-ru", "watan-2004")
SPAWN_DATASET_IDS = (*PRIMARY_DATASET_IDS, "wikiref")
PRIMARY_EXTRACTORS = ("global", "tfidf")
BOOTSTRAP_SEED = 20_260_825
BOOTSTRAP_REPLICAS = 9_999
BOOTSTRAP_MAX_ATTEMPTS = 10_525
MIN_DATASET_MODELS = 20
MIN_CONFIGURATION_SEEDS = 2
PERCENTILES = (2.5, 97.5)
MAXT_QUANTILE = 0.95

VALID = "VALID"
SUPPORT_ONLY_REVIEW = "SUPPORT_ONLY_REVIEW"
OBSERVED_COMPONENT_UNAVAILABLE = "OBSERVED_COMPONENT_UNAVAILABLE"
UNSTABLE_BOOTSTRAP = "UNSTABLE_BOOTSTRAP"
NOT_RUN = "NOT_RUN"
DEGENERATE_MAXT = "DEGENERATE_MAXT"

SECONDARY_STATISTICS_SCHEMA = "intracoh-secondary-statistics-1"
SECONDARY_DATASET_IDS = SPAWN_DATASET_IDS
SECONDARY_CHAIN_EXTRACTORS = ("global", "per-label", "tfidf")
MIN_KL_BRANCHES = ("global", "per-label")
AVAILABLE = "AVAILABLE"
UNAVAILABLE = "UNAVAILABLE"
NOT_APPLICABLE = "NOT_APPLICABLE"
FISHER_BOUNDARY_COMPONENT = "FISHER_BOUNDARY_COMPONENT"
ZERO_RESAMPLED_METRIC_NORMALIZER = "ZERO_RESAMPLED_METRIC_NORMALIZER"

METRIC_SENSITIVITY_PAIRS = (
    ("standard_npmi_top20", "standard_npmi_top10"),
    ("standard_npmi_top50", "standard_npmi_top10"),
    ("standard_npmi_top100", "standard_npmi_top10"),
    ("standard_umass_top20", "standard_umass_top10"),
    ("standard_umass_top50", "standard_umass_top10"),
    ("standard_umass_top100", "standard_umass_top10"),
    ("roder_cv_top20", "roder_cv_top10"),
    ("roder_cv_top50", "roder_cv_top10"),
    ("roder_cv_top100", "roder_cv_top10"),
    ("weighted_phi_ppmi", "weighted_posterior_ppmi"),
    ("weighted_phi_npmi", "weighted_posterior_npmi"),
)
DIVERSITY_SENSITIVITY_PAIRS = (
    ("topic_diversity_nearest_hellinger", "topic_diversity_nearest_js"),
    ("topic_diversity_all_pairs_js", "topic_diversity_nearest_js"),
)


@dataclass(frozen=True, slots=True)
class AnalysisContext:
    """Immutable dataset order and schema boundary for one analysis protocol."""

    primary_dataset_ids: tuple[str, ...]
    spawn_dataset_ids: tuple[str, ...]
    primary_schema: str
    secondary_schema: str

    def __post_init__(self) -> None:
        historical = (PRIMARY_DATASET_IDS, SPAWN_DATASET_IDS,
                      PRIMARY_STATISTICS_SCHEMA, SECONDARY_STATISTICS_SCHEMA)
        extended = ((*PRIMARY_DATASET_IDS, "bbc-news", "scinews", "wos-11967"),
                    (*SPAWN_DATASET_IDS, "bbc-news", "scinews", "wos-11967"),
                    "intracoh-primary-statistics-d200-1", "intracoh-secondary-statistics-d200-1")
        six_core = (("postnauka", "20ng", "watan-2004", "bbc-news", "scinews", "wos-11967"),) * 2 + (
            "intracoh-primary-statistics-d214-1", "intracoh-secondary-statistics-d214-1",
        )
        wikipedia = ((*six_core[0], "ruwiki-good-thematized-2026"),) * 2 + (
            "intracoh-primary-statistics-d250-1", "intracoh-secondary-statistics-d250-1",
        )
        label_itar = (("postnauka", "20ng", "watan-2004", "bbc-news", "ruwiki-good-thematized-2026"),) * 2 + (
            "intracoh-label-itar-no-primary-d255-1", "intracoh-label-itar-reference-statistics-d255-1",
        )
        if (self.primary_dataset_ids, self.spawn_dataset_ids,
                self.primary_schema, self.secondary_schema) not in (historical, extended, six_core, wikipedia, label_itar):
            raise ValueError("analysis context must use a frozen accepted protocol")


HISTORICAL_ANALYSIS_CONTEXT = AnalysisContext(
    PRIMARY_DATASET_IDS, SPAWN_DATASET_IDS,
    PRIMARY_STATISTICS_SCHEMA, SECONDARY_STATISTICS_SCHEMA,
)
D200_ANALYSIS_CONTEXT = AnalysisContext(
    (*PRIMARY_DATASET_IDS, "bbc-news", "scinews", "wos-11967"),
    (*SPAWN_DATASET_IDS, "bbc-news", "scinews", "wos-11967"),
    "intracoh-primary-statistics-d200-1", "intracoh-secondary-statistics-d200-1",
)
D214_ANALYSIS_CONTEXT = AnalysisContext(
    ("postnauka", "20ng", "watan-2004", "bbc-news", "scinews", "wos-11967"),
    ("postnauka", "20ng", "watan-2004", "bbc-news", "scinews", "wos-11967"),
    "intracoh-primary-statistics-d214-1", "intracoh-secondary-statistics-d214-1",
)


D250_ANALYSIS_CONTEXT = AnalysisContext(
    (*D214_ANALYSIS_CONTEXT.primary_dataset_ids, "ruwiki-good-thematized-2026"),
    (*D214_ANALYSIS_CONTEXT.spawn_dataset_ids, "ruwiki-good-thematized-2026"),
    "intracoh-primary-statistics-d250-1", "intracoh-secondary-statistics-d250-1",
)


D255_ANALYSIS_CONTEXT = AnalysisContext(
    ("postnauka", "20ng", "watan-2004", "bbc-news", "ruwiki-good-thematized-2026"),
    ("postnauka", "20ng", "watan-2004", "bbc-news", "ruwiki-good-thematized-2026"),
    "intracoh-label-itar-no-primary-d255-1", "intracoh-label-itar-reference-statistics-d255-1",
)


def _bootstrap_children(analysis_context: AnalysisContext) -> tuple[np.random.SeedSequence, ...]:
    """Keep each retained dataset's accepted D200 child stream after removal."""

    parent = np.random.SeedSequence(BOOTSTRAP_SEED)
    if analysis_context in (D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT, D255_ANALYSIS_CONTEXT):
        children = parent.spawn(len(D200_ANALYSIS_CONTEXT.spawn_dataset_ids) + (analysis_context in (D250_ANALYSIS_CONTEXT, D255_ANALYSIS_CONTEXT)))
        return tuple(children[8 if dataset_id == "ruwiki-good-thematized-2026" else D200_ANALYSIS_CONTEXT.spawn_dataset_ids.index(dataset_id)]
                     for dataset_id in analysis_context.spawn_dataset_ids)
    return tuple(parent.spawn(len(analysis_context.spawn_dataset_ids)))


@dataclass(frozen=True, slots=True)
class SupportRecord:
    """One dataset's common complete-case support."""

    dataset_id: str
    model_ids: tuple[str, ...]
    complete_mask: tuple[bool, ...]
    complete_count: int
    configuration_counts: tuple[tuple[str, int], ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "complete_count": self.complete_count,
            "complete_mask": list(self.complete_mask),
            "configuration_counts": [
                {"configuration": configuration, "count": count}
                for configuration, count in self.configuration_counts
            ],
            "dataset_id": self.dataset_id,
            "model_ids": list(self.model_ids),
            "reasons": [
                {"model_id": model_id, "reasons": list(reasons)}
                for model_id, reasons in self.reasons
            ],
        }


@dataclass(frozen=True, slots=True)
class CorrelationComponent:
    """One observed dataset-level Spearman component."""

    dataset_id: str
    status: str
    reason: str | None
    rho: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "reason": self.reason,
            "rho": self.rho,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class MetricEstimate:
    """Observed primary estimate and cross-dataset heterogeneity summary."""

    metric_id: str
    direction: str
    components: tuple[CorrelationComponent, ...]
    bar_rho: float | None
    minimum: float | None
    maximum: float | None
    value_range: float | None
    positive_count: int | None
    sign_status: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "bar_rho": self.bar_rho,
            "components": [component.to_dict() for component in self.components],
            "direction": self.direction,
            "maximum": self.maximum,
            "metric_id": self.metric_id,
            "minimum": self.minimum,
            "positive_count": self.positive_count,
            "sign_status": self.sign_status,
            "value_range": self.value_range,
        }


@dataclass(frozen=True, slots=True)
class SourceBinding:
    """SHA-256 bindings for one model's two upstream reductions."""

    dataset_id: str
    configuration: str
    seed: int
    model_score_sha256: str
    chain_score_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "chain_score_sha256": self.chain_score_sha256,
            "configuration": self.configuration,
            "dataset_id": self.dataset_id,
            "model_score_sha256": self.model_score_sha256,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class DocumentBinding:
    """Canonical validation-document identity binding."""

    dataset_id: str
    document_count: int
    document_ids_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "document_count": self.document_count,
            "document_ids_sha256": self.document_ids_sha256,
        }


@dataclass(frozen=True, slots=True)
class BootstrapChecksum:
    """Full prescribed int64 draw-stream checksum for one dataset."""

    dataset_id: str
    spawn_key: tuple[int, ...]
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "sha256": self.sha256,
            "spawn_key": list(self.spawn_key),
        }


@dataclass(frozen=True, slots=True)
class InvalidBootstrapReason:
    """One complete reason context for an invalid bootstrap attempt."""

    reason: str
    dataset_id: str
    analysis_block: str
    variant_kind: str
    variant_id: str
    affected_model_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "affected_model_ids": list(self.affected_model_ids),
            "analysis_block": self.analysis_block,
            "dataset_id": self.dataset_id,
            "reason": self.reason,
            "variant_id": self.variant_id,
            "variant_kind": self.variant_kind,
        }


@dataclass(frozen=True, slots=True)
class InvalidBootstrapAttempt:
    """All recoverable reasons for one rejected joint attempt."""

    attempt_index: int
    reasons: tuple[InvalidBootstrapReason, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "attempt_index": self.attempt_index,
            "reasons": [reason.to_dict() for reason in self.reasons],
        }


@dataclass(frozen=True, slots=True)
class BootstrapMetadata:
    """Exact deterministic bootstrap protocol and execution audit."""

    numpy_version: str
    bit_generator: str
    seed_sequence_entropy: int
    spawn_order: tuple[str, ...]
    spawn_keys: tuple[tuple[str, tuple[int, ...]], ...]
    dtype: str
    byte_order: str
    framing: str
    requested_replicas: int
    max_attempts: int
    accepted_replicas: int
    attempts_used: int
    full_stream_attempts: int
    full_stream_sha256: str
    checksums: tuple[BootstrapChecksum, ...]
    invalid_attempt_count: int
    invalid_attempt_rate: float
    invalid_attempts: tuple[InvalidBootstrapAttempt, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted_replicas": self.accepted_replicas,
            "attempts_used": self.attempts_used,
            "bit_generator": self.bit_generator,
            "byte_order": self.byte_order,
            "checksums": [item.to_dict() for item in self.checksums],
            "dtype": self.dtype,
            "framing": self.framing,
            "full_stream_attempts": self.full_stream_attempts,
            "full_stream_sha256": self.full_stream_sha256,
            "invalid_attempt_count": self.invalid_attempt_count,
            "invalid_attempt_rate": self.invalid_attempt_rate,
            "invalid_attempts": [item.to_dict() for item in self.invalid_attempts],
            "max_attempts": self.max_attempts,
            "numpy_version": self.numpy_version,
            "requested_replicas": self.requested_replicas,
            "seed_sequence_entropy": self.seed_sequence_entropy,
            "spawn_keys": [
                {"dataset_id": dataset_id, "spawn_key": list(spawn_key)}
                for dataset_id, spawn_key in self.spawn_keys
            ],
            "spawn_order": list(self.spawn_order),
        }


@dataclass(frozen=True, slots=True)
class Interval:
    """One named raw, unclipped interval."""

    component_id: str
    lower: float
    upper: float

    def to_dict(self) -> dict[str, object]:
        return {
            "component_id": self.component_id,
            "lower": self.lower,
            "upper": self.upper,
        }


@dataclass(frozen=True, slots=True)
class MetricInference:
    """Pointwise bootstrap intervals and one-sided Holm-family inference."""

    metric_id: str
    intervals: tuple[Interval, ...]
    raw_p_value: float
    holm_p_value: float

    def to_dict(self) -> dict[str, object]:
        return {
            "holm_p_value": self.holm_p_value,
            "intervals": [interval.to_dict() for interval in self.intervals],
            "metric_id": self.metric_id,
            "raw_p_value": self.raw_p_value,
        }


@dataclass(frozen=True, slots=True)
class ContrastResult:
    """One canonical unordered metric contrast."""

    first_metric_id: str
    second_metric_id: str
    point_difference: float
    bootstrap_sd: float
    simultaneous_lower: float | None
    simultaneous_upper: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "bootstrap_sd": self.bootstrap_sd,
            "first_metric_id": self.first_metric_id,
            "point_difference": self.point_difference,
            "second_metric_id": self.second_metric_id,
            "simultaneous_lower": self.simultaneous_lower,
            "simultaneous_upper": self.simultaneous_upper,
        }


@dataclass(frozen=True, slots=True)
class PrimaryStatisticsResult:
    """Immutable canonical primary statistical result."""

    schema_version: str
    primary_extractor: str
    point_estimate_status: str
    bootstrap_status: str
    superiority_status: str
    support: tuple[SupportRecord, ...]
    estimates: tuple[MetricEstimate, ...]
    ranking: tuple[str, ...]
    source_bindings: tuple[SourceBinding, ...]
    document_bindings: tuple[DocumentBinding, ...]
    bootstrap: BootstrapMetadata | None
    inference: tuple[MetricInference, ...]
    contrasts: tuple[ContrastResult, ...]
    degenerate_contrasts: tuple[tuple[str, str], ...]
    dominance: tuple[tuple[str, str], ...]
    undominated: tuple[str, ...]
    unique_best: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "bootstrap": None if self.bootstrap is None else self.bootstrap.to_dict(),
            "bootstrap_status": self.bootstrap_status,
            "contrasts": [item.to_dict() for item in self.contrasts],
            "degenerate_contrasts": [
                {"first_metric_id": first, "second_metric_id": second}
                for first, second in self.degenerate_contrasts
            ],
            "document_bindings": [item.to_dict() for item in self.document_bindings],
            "dominance": [
                {"dominant_metric_id": first, "dominated_metric_id": second}
                for first, second in self.dominance
            ],
            "estimates": [item.to_dict() for item in self.estimates],
            "inference": [item.to_dict() for item in self.inference],
            "primary_extractor": self.primary_extractor,
            "point_estimate_status": self.point_estimate_status,
            "ranking": list(self.ranking),
            "schema_version": self.schema_version,
            "source_bindings": [item.to_dict() for item in self.source_bindings],
            "superiority_status": self.superiority_status,
            "support": [item.to_dict() for item in self.support],
            "undominated": list(self.undominated),
            "unique_best": self.unique_best,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


def analyze_primary_statistics(
    *,
    model_scores: Mapping[str, Mapping[str, Mapping[int, ModelScoreResult]]],
    chain_scores: Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]],
    validation_document_ids: Mapping[str, Sequence[str]],
    primary_extractor: str,
    trusted_source_bindings: Sequence[SourceBinding],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> PrimaryStatisticsResult:
    """Compute the exact primary D-120 joint analysis from validated reductions."""

    if analysis_context == D255_ANALYSIS_CONTEXT:
        raise ValueError("D255 is limited to LabelITAR reference statistics")

    if primary_extractor not in PRIMARY_EXTRACTORS:
        raise ValueError("primary_extractor must be global or tfidf")
    if analysis_context in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT) and primary_extractor != "tfidf":
        raise ValueError(f"{'D214' if analysis_context == D214_ANALYSIS_CONTEXT else 'D200'} primary extractor must be tfidf")
    documents = _validate_documents(validation_document_ids, analysis_context=analysis_context)
    models, chains, sources = _validate_grid(
        model_scores,
        chain_scores,
        documents,
        primary_extractor,
        trusted_source_bindings,
        analysis_context=analysis_context,
    )
    document_bindings = tuple(
        DocumentBinding(
            dataset_id,
            len(documents[dataset_id]),
            sha256(canonical_json_bytes(list(documents[dataset_id]))).hexdigest(),
        )
        for dataset_id in analysis_context.primary_dataset_ids
    )
    support, complete_indices = _support(models, chains, analysis_context=analysis_context)
    if any(
        row.complete_count < MIN_DATASET_MODELS
        or any(count < MIN_CONFIGURATION_SEEDS for _, count in row.configuration_counts)
        for row in support
    ):
        return _base_result(
            primary_extractor, SUPPORT_ONLY_REVIEW, NOT_RUN, NOT_RUN,
            support, (), (), sources, document_bindings,
            analysis_context=analysis_context,
        )

    estimates = _observed_estimates(models, chains, complete_indices, analysis_context=analysis_context)
    if any(item.bar_rho is None for item in estimates):
        return _base_result(
            primary_extractor,
            OBSERVED_COMPONENT_UNAVAILABLE,
            OBSERVED_COMPONENT_UNAVAILABLE,
            NOT_RUN,
            support,
            estimates,
            (),
            sources,
            document_bindings,
            analysis_context=analysis_context,
        )
    ranking = tuple(
        item.metric_id
        for item in sorted(
            estimates,
            key=lambda item: (-item.bar_rho, item.metric_id),  # type: ignore[operator]
        )
    )

    bootstrap, replicas = _bootstrap(
        documents, models, chains, complete_indices, primary_extractor,
        analysis_context=analysis_context,
    )
    if replicas.shape[0] != BOOTSTRAP_REPLICAS:
        return _base_result(
            primary_extractor, VALID, UNSTABLE_BOOTSTRAP, NOT_RUN,
            support, estimates, ranking, sources, document_bindings,
            bootstrap=bootstrap,
            analysis_context=analysis_context,
        )

    inference = _inference(estimates, replicas, analysis_context=analysis_context)
    contrasts, degenerate, dominance, undominated, unique_best = _superiority(
        estimates, replicas,
        analysis_context=analysis_context,
    )
    return PrimaryStatisticsResult(
        analysis_context.primary_schema,
        primary_extractor,
        VALID,
        VALID,
        DEGENERATE_MAXT if degenerate else VALID,
        support,
        estimates,
        ranking,
        sources,
        document_bindings,
        bootstrap,
        inference,
        contrasts,
        degenerate,
        dominance,
        undominated,
        unique_best,
    )


def validate_primary_statistics_payload(
    value: Mapping[str, object],
    *,
    model_scores: Mapping[str, Mapping[str, Mapping[int, ModelScoreResult]]],
    chain_scores: Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]],
    validation_document_ids: Mapping[str, Sequence[str]],
    primary_extractor: str,
    trusted_source_bindings: Sequence[SourceBinding],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> PrimaryStatisticsResult:
    """Recompute from bound sources and reject any serialized payload mutation."""

    if not isinstance(value, Mapping):
        raise ValueError("primary statistics payload must be an object")
    expected = analyze_primary_statistics(
        model_scores=model_scores,
        chain_scores=chain_scores,
        validation_document_ids=validation_document_ids,
        primary_extractor=primary_extractor,
        trusted_source_bindings=trusted_source_bindings,
        analysis_context=analysis_context,
    )
    try:
        observed = canonical_json_bytes(value)
    except (TypeError, ValueError) as error:
        raise ValueError("primary statistics payload is not canonical JSON") from error
    if observed != expected.canonical_bytes:
        raise ValueError("primary statistics payload differs from recomputed sources")
    return expected


def _base_result(
    extractor: str,
    point_status: str,
    bootstrap_status: str,
    superiority_status: str,
    support: tuple[SupportRecord, ...],
    estimates: tuple[MetricEstimate, ...],
    ranking: tuple[str, ...],
    sources: tuple[SourceBinding, ...],
    documents: tuple[DocumentBinding, ...],
    *,
    bootstrap: BootstrapMetadata | None = None,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> PrimaryStatisticsResult:
    return PrimaryStatisticsResult(
        analysis_context.primary_schema, extractor, point_status, bootstrap_status,
        superiority_status, support, estimates, ranking, sources, documents,
        bootstrap, (), (), (), (), (), None,
    )


def _validate_documents(
    value: Mapping[str, Sequence[str]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> dict[str, tuple[str, ...]]:
    if type(analysis_context) is not AnalysisContext:
        raise TypeError("analysis_context must be AnalysisContext")
    if not isinstance(value, Mapping) or tuple(value) != analysis_context.primary_dataset_ids:
        raise ValueError("validation_document_ids must use the exact four-dataset order")
    result: dict[str, tuple[str, ...]] = {}
    for dataset_id in analysis_context.primary_dataset_ids:
        rows = value[dataset_id]
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise TypeError("validation document IDs must be sequences")
        identifiers = tuple(rows)
        if (
            not identifiers
            or any(type(item) is not str or not item for item in identifiers)
            or len(set(identifiers)) != len(identifiers)
        ):
            raise ValueError("validation document IDs must be unique non-empty strings")
        result[dataset_id] = identifiers
    return result


def _validate_grid(
    model_scores: Mapping[str, Mapping[str, Mapping[int, ModelScoreResult]]],
    chain_scores: Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]],
    documents: Mapping[str, tuple[str, ...]],
    extractor: str,
    trusted_source_bindings: Sequence[SourceBinding],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[
    dict[str, tuple[ModelScoreResult, ...]],
    dict[str, tuple[ChainScoreResult, ...]],
    tuple[SourceBinding, ...],
]:
    if (
        not isinstance(model_scores, Mapping)
        or not isinstance(chain_scores, Mapping)
        or tuple(model_scores) != analysis_context.primary_dataset_ids
        or tuple(chain_scores) != analysis_context.primary_dataset_ids
    ):
        raise ValueError("score sources must use the exact four-dataset order")
    if isinstance(trusted_source_bindings, (str, bytes)) or not isinstance(
        trusted_source_bindings, Sequence
    ):
        raise TypeError("trusted_source_bindings must be an ordered sequence")
    trusted = tuple(trusted_source_bindings)
    expected_slots = tuple(
        (dataset_id, configuration, seed)
        for dataset_id in analysis_context.primary_dataset_ids
        for configuration in CANDIDATE_IDS
        for seed in SEEDS
    )
    if len(trusted) != len(expected_slots):
        raise ValueError("trusted source binding inventory differs")
    for binding, slot in zip(trusted, expected_slots, strict=True):
        if type(binding) is not SourceBinding:
            raise TypeError("trusted source binding must be SourceBinding")
        if (
            type(binding.dataset_id) is not str
            or type(binding.configuration) is not str
            or type(binding.seed) is not int
            or (binding.dataset_id, binding.configuration, binding.seed) != slot
        ):
            raise ValueError("trusted source binding slot identity differs")
        if any(
            type(digest) is not str
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in (binding.model_score_sha256, binding.chain_score_sha256)
        ):
            raise ValueError("trusted source binding SHA-256 differs")

    models: dict[str, tuple[ModelScoreResult, ...]] = {}
    chains: dict[str, tuple[ChainScoreResult, ...]] = {}
    binding_index = 0
    for dataset_id in analysis_context.primary_dataset_ids:
        model_configurations = model_scores[dataset_id]
        chain_configurations = chain_scores[dataset_id]
        if (
            not isinstance(model_configurations, Mapping)
            or not isinstance(chain_configurations, Mapping)
            or tuple(model_configurations) != CANDIDATE_IDS
            or tuple(chain_configurations) != CANDIDATE_IDS
        ):
            raise ValueError("score sources must use the exact configuration order")
        dataset_models: list[ModelScoreResult] = []
        dataset_chains: list[ChainScoreResult] = []
        for configuration in CANDIDATE_IDS:
            model_seeds = model_configurations[configuration]
            chain_seeds = chain_configurations[configuration]
            if (
                not isinstance(model_seeds, Mapping)
                or not isinstance(chain_seeds, Mapping)
                or tuple(model_seeds) != SEEDS
                or tuple(chain_seeds) != SEEDS
                or any(type(seed) is not int for seed in model_seeds)
                or any(type(seed) is not int for seed in chain_seeds)
            ):
                raise ValueError("score sources must use the exact seed order")
            for seed in SEEDS:
                model = model_seeds[seed]
                chain = chain_seeds[seed]
                if type(model) is not ModelScoreResult:
                    raise TypeError("model score source must be ModelScoreResult")
                validated_model = validate_model_score_payload(model.to_dict())
                if validated_model.canonical_bytes != model.canonical_bytes:
                    raise ValueError("model score source differs from validated payload")
                _validate_chain_source(chain, dataset_id, extractor, documents[dataset_id])
                binding = trusted[binding_index]
                binding_index += 1
                if (
                    sha256(model.canonical_bytes).hexdigest()
                    != binding.model_score_sha256
                    or sha256(chain.canonical_bytes).hexdigest()
                    != binding.chain_score_sha256
                ):
                    raise ValueError("score source differs from trusted source binding")
                dataset_models.append(model)
                dataset_chains.append(chain)
        models[dataset_id] = tuple(dataset_models)
        chains[dataset_id] = tuple(dataset_chains)
    return models, chains, trusted


def _validate_chain_source(
    value: ChainScoreResult,
    dataset_id: str,
    extractor: str,
    document_ids: tuple[str, ...],
) -> None:
    if type(value) is not ChainScoreResult:
        raise TypeError("chain score source must be ChainScoreResult")
    if (
        value.schema_version != CHAIN_SCORE_SCHEMA
        or value.dataset != dataset_id
        or value.extractor != extractor
        or tuple(value.document_ids) != document_ids
    ):
        raise ValueError("chain score source identity differs")
    topics = tuple(value.specific_topic_ids)
    if (
        len(topics) != 20
        or any(type(topic_id) is not str or not topic_id for topic_id in topics)
        or len(set(topics)) != len(topics)
    ):
        raise ValueError("chain score must use exactly 20 unique specific topics")
    contributions = tuple(
        _payload_contribution(row.to_dict(), index, document_ids, topics)
        for index, row in enumerate(value.contributions)
    )
    document_order = {
        document_id: index for index, document_id in enumerate(document_ids)
    }
    keys = tuple(
        (document_order[row.document_id], row.first_occurrence_index, row.chain_id)
        for row in contributions
    )
    identities = tuple((row.document_id, row.chain_id) for row in contributions)
    if (
        any(row.first_occurrence_index < 0 for row in contributions)
        or keys != tuple(sorted(keys))
        or len(set(identities)) != len(identities)
    ):
        raise ValueError("chain contribution order or identity differs")
    comparison_ready = Counter(
        row.document_id
        for row in contributions
        if row.status == CHAIN_VALID
        or row.reason in {"ARGMAX_TIE", "NO_COMPARISON_CHAIN"}
    )
    if any(
        (row.reason == "NO_COMPARISON_CHAIN")
        != (comparison_ready[row.document_id] == 1)
        for row in contributions
        if row.status == CHAIN_VALID or row.reason == "NO_COMPARISON_CHAIN"
    ):
        raise ValueError("comparison-chain status differs from document support")

    if len(value.topics) != len(topics):
        raise ValueError("topic summary inventory differs")
    topic_rows = tuple(
        _payload_topic(row.to_dict(), index, topic_id, contributions)
        for index, (row, topic_id) in enumerate(
            zip(value.topics, topics, strict=True)
        )
    )
    valid_rows = tuple(row for row in contributions if row.status == CHAIN_VALID)
    expected_aggregates = _chain_aggregates(valid_rows, document_ids, topics)
    total = len(contributions)
    valid = len(valid_rows)
    attempts = sum(
        row.status == CHAIN_VALID
        or row.reason in {"ARGMAX_TIE", "NO_COMPARISON_CHAIN"}
        for row in contributions
    )
    ties = sum(row.reason == "ARGMAX_TIE" for row in contributions)
    tie_rate = ties / attempts if attempts else 0.0
    if any(
        type(count) is not int or count < 0
        for count in (
            value.total_chain_count,
            value.valid_chain_count,
            value.assignment_attempt_count,
            value.tie_count,
        )
    ):
        raise ValueError("chain score counts must be non-negative integers")
    if (
        value.total_chain_count != total
        or value.valid_chain_count != valid
        or value.assignment_attempt_count != attempts
        or value.tie_count != ties
        or type(value.tie_rate) is not float
        or not math.isfinite(value.tie_rate)
        or value.tie_rate != tie_rate
        or (
            value.chain_micro_mean,
            value.document_macro_mean,
            value.topic_macro_mean,
        )
        != expected_aggregates
    ):
        raise ValueError("chain score counts or aggregate reductions differ")
    if value.status == CHAIN_VALID:
        if (
            value.reason is not None
            or not valid_rows
            or any(
                row.status == CHAIN_STRUCTURAL_MISSING
                and row.reason != "NO_ASSIGNED_CHAINS"
                for row in topic_rows
            )
        ):
            raise ValueError("valid chain score status differs")
    elif value.status == CHAIN_STRUCTURAL_MISSING:
        if (
            value.reason != "no_valid_chain_deltas"
            or valid_rows
            or any(
                (row.status, row.reason, row.value, row.support_count)
                != (CHAIN_STRUCTURAL_MISSING, "NO_ASSIGNED_CHAINS", None, 0)
                for row in topic_rows
            )
        ):
            raise ValueError("structurally missing chain score status differs")
    elif value.status == METHOD_UNAVAILABLE:
        if (
            extractor == "tfidf"
            or not isinstance(value.reason, str)
            or not value.reason.strip()
            or contributions
            or any(
                (row.status, row.reason, row.value, row.support_count)
                != (CHAIN_STRUCTURAL_MISSING, METHOD_UNAVAILABLE, None, 0)
                for row in topic_rows
            )
        ):
            raise ValueError("unavailable chain score sentinel differs")
    else:
        raise ValueError("chain score status differs")
    canonical = ChainScoreResult(
        CHAIN_SCORE_SCHEMA,
        dataset_id,
        extractor,
        value.status,
        value.reason,
        document_ids,
        topics,
        contributions,
        topic_rows,
        total,
        valid,
        attempts,
        ties,
        tie_rate,
        *expected_aggregates,
    )
    if canonical.canonical_bytes != value.canonical_bytes:
        raise ValueError("chain score source differs from canonical reduction")


def _support(
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, tuple[ChainScoreResult, ...]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[tuple[SupportRecord, ...], dict[str, tuple[int, ...]]]:
    support: list[SupportRecord] = []
    complete_indices: dict[str, tuple[int, ...]] = {}
    for dataset_id in analysis_context.primary_dataset_ids:
        mask: list[bool] = []
        reason_rows: list[tuple[str, tuple[str, ...]]] = []
        model_ids: list[str] = []
        for index, (model, chain) in enumerate(
            zip(models[dataset_id], chains[dataset_id], strict=True)
        ):
            configuration = CANDIDATE_IDS[index // len(SEEDS)]
            seed = SEEDS[index % len(SEEDS)]
            model_id = f"{configuration}/seed-{seed}"
            model_ids.append(model_id)
            reasons: list[str] = []
            if (
                chain.status != CHAIN_VALID
                or chain.chain_micro_mean is None
                or not math.isfinite(chain.chain_micro_mean)
            ):
                reasons.append(f"CHAIN:{chain.status}:{chain.reason}")
            by_metric = {row.metric_id: row for row in model.observations}
            for metric_id in CONFIRMATORY_METRIC_IDS:
                row = by_metric[metric_id]
                if row.status != MODEL_VALID or row.value is None or not math.isfinite(row.value):
                    reasons.append(f"METRIC:{metric_id}:{row.status}:{row.reason}")
            mask.append(not reasons)
            if reasons:
                reason_rows.append((model_id, tuple(reasons)))
        indices = tuple(index for index, complete in enumerate(mask) if complete)
        complete_indices[dataset_id] = indices
        configuration_counts = tuple(
            (
                configuration,
                sum(mask[offset + seed_index] for seed_index in range(len(SEEDS))),
            )
            for configuration_index, configuration in enumerate(CANDIDATE_IDS)
            for offset in (configuration_index * len(SEEDS),)
        )
        support.append(
            SupportRecord(
                dataset_id, tuple(model_ids), tuple(mask), len(indices),
                configuration_counts, tuple(reason_rows),
            )
        )
    return tuple(support), complete_indices


def _metric_rows(model: ModelScoreResult) -> dict[str, tuple[str, float]]:
    return {
        row.metric_id: (row.direction, row.value)  # type: ignore[arg-type]
        for row in model.observations
        if row.metric_id in CONFIRMATORY_METRIC_IDS
    }


def _confirmatory_directions(
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> dict[str, str]:
    first = models[analysis_context.primary_dataset_ids[0]][0]
    directions = {
        row.metric_id: row.direction
        for row in first.observations
        if row.metric_id in CONFIRMATORY_METRIC_IDS
    }
    if tuple(directions) != CONFIRMATORY_METRIC_IDS or any(
        direction not in ("maximize", "minimize") for direction in directions.values()
    ):
        raise ValueError("confirmatory metric direction roster differs")
    for dataset_id in analysis_context.primary_dataset_ids:
        for model in models[dataset_id]:
            if {
                metric_id: _metric_rows(model)[metric_id][0]
                for metric_id in CONFIRMATORY_METRIC_IDS
            } != directions:
                raise ValueError("confirmatory metric directions differ across models")
    return directions


def _observed_estimates(
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, tuple[ChainScoreResult, ...]],
    indices: Mapping[str, tuple[int, ...]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[MetricEstimate, ...]:
    estimates: list[MetricEstimate] = []
    directions = _confirmatory_directions(models, analysis_context=analysis_context)
    for metric_id in CONFIRMATORY_METRIC_IDS:
        components: list[CorrelationComponent] = []
        for dataset_id in analysis_context.primary_dataset_ids:
            selected = indices[dataset_id]
            reference = np.asarray(
                [chains[dataset_id][index].chain_micro_mean for index in selected],
                dtype=np.float64,
            )
            raw_metric = np.asarray(
                [_metric_rows(models[dataset_id][index])[metric_id][1] for index in selected],
                dtype=np.float64,
            )
            metric = raw_metric if directions[metric_id] == "maximize" else -raw_metric
            if np.all(reference == reference[0]):
                components.append(CorrelationComponent(
                    dataset_id, "UNAVAILABLE", "CONSTANT_REFERENCE_VECTOR", None
                ))
            elif np.all(metric == metric[0]):
                components.append(CorrelationComponent(
                    dataset_id, "UNAVAILABLE", "CONSTANT_METRIC_VECTOR", None
                ))
            else:
                rho = float(spearmanr(reference, metric).statistic)
                if not math.isfinite(rho):
                    raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: observed rho")
                components.append(CorrelationComponent(dataset_id, "AVAILABLE", None, rho))
        values = [component.rho for component in components]
        if any(value is None for value in values):
            estimates.append(MetricEstimate(
                metric_id, directions[metric_id], tuple(components),
                None, None, None, None, None, None,
            ))
            continue
        numeric = tuple(float(value) for value in values)
        minimum = min(numeric)
        maximum = max(numeric)
        estimates.append(MetricEstimate(
            metric_id,
            directions[metric_id],
            tuple(components),
            math.fsum(numeric) / len(numeric),
            minimum,
            maximum,
            maximum - minimum,
            sum(value > 0.0 for value in numeric),
            "NO_SIGN_DISAGREEMENT"
            if all(value > 0.0 for value in numeric)
            else "SIGN_DISAGREEMENT",
        ))
    return tuple(estimates)


def _bootstrap(
    documents: Mapping[str, tuple[str, ...]],
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, tuple[ChainScoreResult, ...]],
    indices: Mapping[str, tuple[int, ...]],
    primary_extractor: str,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[BootstrapMetadata, np.ndarray]:
    children = _bootstrap_children(analysis_context)
    generators = {
        dataset_id: np.random.Generator(np.random.PCG64(child))
        for dataset_id, child in zip(analysis_context.spawn_dataset_ids, children, strict=True)
        if dataset_id in analysis_context.primary_dataset_ids
    }
    hashes = {dataset_id: sha256() for dataset_id in analysis_context.primary_dataset_ids}
    full_hash = sha256()
    context_masks: dict[
        tuple[str, str, str, str, tuple[str, ...]], np.ndarray
    ] = {}
    directions = _confirmatory_directions(models, analysis_context=analysis_context)
    metric_ranks: dict[str, np.ndarray] = {}
    contribution_sums: dict[str, np.ndarray] = {}
    contribution_counts: dict[str, np.ndarray] = {}
    selected_model_ids: dict[str, tuple[str, ...]] = {}
    for dataset_id in analysis_context.primary_dataset_ids:
        selected = indices[dataset_id]
        selected_model_ids[dataset_id] = tuple(
            f"{CANDIDATE_IDS[index // len(SEEDS)]}/seed-{SEEDS[index % len(SEEDS)]}"
            for index in selected
        )
        raw_metric_rows: list[list[float]] = []
        sums = np.zeros((len(selected), len(documents[dataset_id])), dtype=np.float64)
        counts = np.zeros((len(selected), len(documents[dataset_id])), dtype=np.int64)
        document_positions = {
            document_id: position
            for position, document_id in enumerate(documents[dataset_id])
        }
        for model_position, index in enumerate(selected):
            by_metric = _metric_rows(models[dataset_id][index])
            raw_metric_rows.append([
                by_metric[metric_id][1]
                if directions[metric_id] == "maximize"
                else -by_metric[metric_id][1]
                for metric_id in CONFIRMATORY_METRIC_IDS
            ])
            per_document: dict[int, list[float]] = {}
            for row in chains[dataset_id][index].contributions:
                if row.status == CHAIN_VALID:
                    position = document_positions[row.document_id]
                    per_document.setdefault(position, []).append(row.delta)  # type: ignore[arg-type]
            for position, values in per_document.items():
                sums[model_position, position] = math.fsum(values)
                counts[model_position, position] = len(values)
        raw_metrics = np.asarray(raw_metric_rows, dtype=np.float64)
        metric_ranks[dataset_id] = np.column_stack([
            rankdata(raw_metrics[:, column], method="average")
            for column in range(len(CONFIRMATORY_METRIC_IDS))
        ])
        contribution_sums[dataset_id] = sums
        contribution_counts[dataset_id] = counts

    reductions = None
    stream = None
    if analysis_context in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT):
        reductions, _, stream = _prepare_secondary_bootstrap_statistics(
            {primary_extractor: chains}, {}, documents, primary_extractor,
            validation_perplexity_only=True, analysis_context=analysis_context,
        )
    else:
        draws: dict[str, np.ndarray] = {}
        for dataset_id in analysis_context.primary_dataset_ids:
            size = len(documents[dataset_id])
            draw = generators[dataset_id].integers(
                0,
                size,
                size=(BOOTSTRAP_MAX_ATTEMPTS, size),
                dtype=np.int64,
                endpoint=False,
            )
            draws[dataset_id] = draw
            hashes[dataset_id].update(np.asarray(draw, dtype="<i8").tobytes(order="C"))
        for attempt in range(BOOTSTRAP_MAX_ATTEMPTS):
            for dataset_id in analysis_context.primary_dataset_ids:
                full_hash.update(
                    np.asarray(draws[dataset_id][attempt], dtype="<i8").tobytes(order="C")
                )

    dataset_rhos: list[np.ndarray] = []
    joint_valid = np.ones(BOOTSTRAP_MAX_ATTEMPTS, dtype=bool)
    for dataset_id in analysis_context.primary_dataset_ids:
        if reductions is None:
            size = len(documents[dataset_id])
            multiplicities = np.zeros((BOOTSTRAP_MAX_ATTEMPTS, size), dtype=np.int64)
            attempt_rows = np.repeat(np.arange(BOOTSTRAP_MAX_ATTEMPTS), size)
            np.add.at(multiplicities, (attempt_rows, draws[dataset_id].ravel()), 1)
            numerators = multiplicities @ contribution_sums[dataset_id].T
            denominators = multiplicities @ contribution_counts[dataset_id].T
            reference = np.zeros_like(numerators, dtype=np.float64)
            np.divide(numerators, denominators, out=reference, where=denominators > 0)
            zero_support = denominators == 0
        else:
            _, all_reference, all_zero = reductions[(primary_extractor, dataset_id, "chain_micro")]
            reference = all_reference[:, indices[dataset_id]].copy()
            zero_support = all_zero[:, indices[dataset_id]]
            reference[zero_support] = 0.0
        supported = ~np.any(zero_support, axis=1)
        for model_position, index in enumerate(indices[dataset_id]):
            configuration = CANDIDATE_IDS[index // len(SEEDS)]
            seed = SEEDS[index % len(SEEDS)]
            context_masks[(
                "NO_RESAMPLED_REFERENCE_SUPPORT", dataset_id, "reference",
                primary_extractor, (f"{configuration}/seed-{seed}",),
            )] = zero_support[:, model_position]
        if not np.all(np.isfinite(reference[supported])):
            raise ValueError(
                "BOOTSTRAP_INVARIANT_VIOLATION: chain-micro arithmetic"
            )
        constant_reference = supported & np.all(reference == reference[:, :1], axis=1)
        context_masks[(
            "CONSTANT_REFERENCE_VECTOR",
            dataset_id,
            "reference",
            primary_extractor,
            selected_model_ids[dataset_id],
        )] = constant_reference
        reference_ranks = rankdata(reference, axis=1, method="average")
        centered_reference = reference_ranks - reference_ranks.mean(axis=1, keepdims=True)
        reference_norms = np.linalg.norm(centered_reference, axis=1)
        centered_metrics = metric_ranks[dataset_id] - metric_ranks[dataset_id].mean(axis=0)
        metric_norms = np.linalg.norm(centered_metrics, axis=0)
        constant_metrics = metric_norms == 0.0
        eligible_for_metric = supported & ~constant_reference
        for metric_index in np.flatnonzero(constant_metrics):
            context_masks[(
                "CONSTANT_METRIC_VECTOR",
                dataset_id,
                "metric",
                CONFIRMATORY_METRIC_IDS[int(metric_index)],
                selected_model_ids[dataset_id],
            )] = eligible_for_metric
        valid = eligible_for_metric & ~np.any(constant_metrics)
        joint_valid &= valid
        safe_reference_norms = np.where(reference_norms == 0.0, 1.0, reference_norms)
        safe_metric_norms = np.where(metric_norms == 0.0, 1.0, metric_norms)
        rho = (
            centered_reference @ centered_metrics
            / (safe_reference_norms[:, None] * safe_metric_norms[None, :])
        )
        if not np.all(np.isfinite(rho[valid])):
            raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: nonfinite rho")
        dataset_rhos.append(rho)

    valid_indices = np.flatnonzero(joint_valid)[:BOOTSTRAP_REPLICAS]
    accepted = len(valid_indices)
    attempts_used = (
        int(valid_indices[-1]) + 1 if accepted == BOOTSTRAP_REPLICAS
        else BOOTSTRAP_MAX_ATTEMPTS
    )
    invalid_attempts: list[InvalidBootstrapAttempt] = []
    ordered_contexts = sorted(context_masks.items(), key=lambda item: item[0])
    for attempt_index in np.flatnonzero(~joint_valid[:attempts_used]):
        reasons = tuple(
            InvalidBootstrapReason(
                reason,
                dataset_id,
                "primary",
                variant_kind,
                variant_id,
                affected_model_ids,
            )
            for (
                reason,
                dataset_id,
                variant_kind,
                variant_id,
                affected_model_ids,
            ), mask in ordered_contexts
            if mask[int(attempt_index)]
        )
        if not reasons:
            raise ValueError(
                "BOOTSTRAP_INVARIANT_VIOLATION: invalid attempt lacks reasons"
            )
        invalid_attempts.append(
            InvalidBootstrapAttempt(int(attempt_index), reasons)
        )
    invalid_attempt_count = attempts_used - accepted
    if invalid_attempt_count != len(invalid_attempts):
        raise ValueError(
            "BOOTSTRAP_INVARIANT_VIOLATION: invalid attempt accounting"
        )
    components = np.stack([rho[valid_indices] for rho in dataset_rhos], axis=1)
    bars = np.mean(components, axis=1, dtype=np.float64)
    array = np.concatenate((components, bars[:, None, :]), axis=1)
    if not np.all(np.isfinite(array)):
        raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: nonfinite replica")

    metadata = BootstrapMetadata(
        np.__version__, "PCG64", BOOTSTRAP_SEED, analysis_context.spawn_dataset_ids,
        tuple(
            (dataset_id, tuple(child.spawn_key))
            for dataset_id, child in zip(analysis_context.spawn_dataset_ids, children, strict=True)
        ),
        "int64", "little-endian", "attempt-major/dataset-order/raw-fixed-length",
        BOOTSTRAP_REPLICAS, BOOTSTRAP_MAX_ATTEMPTS, accepted, attempts_used,
        BOOTSTRAP_MAX_ATTEMPTS, full_hash.hexdigest() if stream is None else stream.full_stream_sha256,
        tuple(
            BootstrapChecksum(dataset_id, tuple(child.spawn_key), (hashes[dataset_id].hexdigest() if stream is None else next(row.sha256 for row in stream.checksums if row.dataset_id == dataset_id)))
            for dataset_id, child in ((dataset_id, children[analysis_context.spawn_dataset_ids.index(dataset_id)]) for dataset_id in analysis_context.primary_dataset_ids)
        ),
        invalid_attempt_count,
        invalid_attempt_count / attempts_used,
        tuple(invalid_attempts),
    )
    return metadata, array


def _holm(
    raw: Mapping[str, float], metric_ids: Sequence[str] = CONFIRMATORY_METRIC_IDS,
) -> dict[str, float]:
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(metric_ids)
    for index, (metric_id, value) in enumerate(
        sorted(raw.items(), key=lambda item: (item[1], item[0]))
    ):
        running = max(running, min(1.0, (count - index) * value))
        adjusted[metric_id] = running
    return adjusted


def _inference(
    estimates: tuple[MetricEstimate, ...], replicas: np.ndarray,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[MetricInference, ...]:
    raw_p: dict[str, float] = {}
    for metric_index, estimate in enumerate(estimates):
        observed = estimate.bar_rho
        if observed is None:
            raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: missing observed bar_rho")
        raw_p[estimate.metric_id] = (
            1.0
            if observed <= 0.0
            else (
                1
                + int(np.count_nonzero(
                    replicas[:, len(analysis_context.primary_dataset_ids), metric_index] - observed >= observed
                ))
            ) / (BOOTSTRAP_REPLICAS + 1)
        )
    adjusted = _holm(raw_p)
    component_ids = (*analysis_context.primary_dataset_ids, "bar_rho")
    result: list[MetricInference] = []
    for metric_index, estimate in enumerate(estimates):
        bounds = np.percentile(
            replicas[:, :, metric_index], PERCENTILES, axis=0, method="linear"
        )
        if not np.all(np.isfinite(bounds)):
            raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: nonfinite percentile")
        result.append(MetricInference(
            estimate.metric_id,
            tuple(
                Interval(component_id, float(bounds[0, index]), float(bounds[1, index]))
                for index, component_id in enumerate(component_ids)
            ),
            raw_p[estimate.metric_id],
            adjusted[estimate.metric_id],
        ))
    return tuple(result)


def _superiority(
    estimates: tuple[MetricEstimate, ...], replicas: np.ndarray,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
    *, metric_ids: Sequence[str] = CONFIRMATORY_METRIC_IDS,
) -> tuple[
    tuple[ContrastResult, ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
    str | None,
]:
    pairs = tuple(
        (first, second)
        for first in range(len(metric_ids))
        for second in range(first + 1, len(metric_ids))
    )
    point = np.asarray([estimate.bar_rho for estimate in estimates], dtype=np.float64)
    bootstrap_bar = replicas[:, len(analysis_context.primary_dataset_ids), :]
    differences = np.column_stack([
        bootstrap_bar[:, first] - bootstrap_bar[:, second]
        for first, second in pairs
    ])
    point_differences = np.asarray([
        point[first] - point[second] for first, second in pairs
    ])
    standard_deviations = np.std(differences, axis=0, ddof=1)
    if not np.all(np.isfinite(standard_deviations)):
        raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: nonfinite contrast SD")
    degenerate_indices = tuple(int(index) for index in np.flatnonzero(standard_deviations == 0.0))
    degenerate = tuple(
        (metric_ids[pairs[index][0]], metric_ids[pairs[index][1]])
        for index in degenerate_indices
    )
    if degenerate:
        return (
            tuple(
                ContrastResult(
                    metric_ids[first],
                    metric_ids[second],
                    float(point_differences[index]),
                    float(standard_deviations[index]),
                    None,
                    None,
                )
                for index, (first, second) in enumerate(pairs)
            ),
            degenerate,
            (),
            (),
            None,
        )
    studentized = np.abs(
        (differences - point_differences[None, :]) / standard_deviations[None, :]
    )
    maximum = np.max(studentized, axis=1)
    quantile = float(np.percentile(maximum, MAXT_QUANTILE * 100, method="linear"))
    if not math.isfinite(quantile):
        raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: nonfinite max-T quantile")
    contrast_rows: list[ContrastResult] = []
    dominance: list[tuple[str, str]] = []
    for index, (first, second) in enumerate(pairs):
        lower = float(point_differences[index] - quantile * standard_deviations[index])
        upper = float(point_differences[index] + quantile * standard_deviations[index])
        first_id = metric_ids[first]
        second_id = metric_ids[second]
        contrast_rows.append(ContrastResult(
            first_id, second_id, float(point_differences[index]),
            float(standard_deviations[index]), lower, upper,
        ))
        if lower > 0.0:
            dominance.append((first_id, second_id))
        elif upper < 0.0:
            dominance.append((second_id, first_id))
    dominated = {second for _, second in dominance}
    undominated = tuple(
        metric_id for metric_id in metric_ids if metric_id not in dominated
    )
    unique = next(
        (
            metric_id
            for metric_id in metric_ids
            if sum(first == metric_id for first, _ in dominance)
            == len(metric_ids) - 1
        ),
        None,
    )
    return tuple(contrast_rows), (), tuple(dominance), undominated, unique


@dataclass(frozen=True, slots=True)
class SecondarySourceBinding:
    """Trusted hashes for every D-149 upstream slot payload."""

    dataset_id: str
    configuration: str
    seed: int
    model_score_sha256: str
    validation_perplexity_sha256: str
    global_chain_score_sha256: str | None
    per_label_chain_score_sha256: str | None
    tfidf_chain_score_sha256: str
    global_min_kl_score_sha256: str | None
    per_label_min_kl_score_sha256: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "configuration": self.configuration,
            "dataset_id": self.dataset_id,
            "global_chain_score_sha256": self.global_chain_score_sha256,
            "global_min_kl_score_sha256": self.global_min_kl_score_sha256,
            "model_score_sha256": self.model_score_sha256,
            "per_label_chain_score_sha256": self.per_label_chain_score_sha256,
            "per_label_min_kl_score_sha256": self.per_label_min_kl_score_sha256,
            "seed": self.seed,
            "tfidf_chain_score_sha256": self.tfidf_chain_score_sha256,
            "validation_perplexity_sha256": self.validation_perplexity_sha256,
        }


@dataclass(frozen=True, slots=True)
class SecondaryEstimate:
    """Dataset components and an optional four-core arithmetic aggregate."""

    components: tuple[CorrelationComponent, ...]
    aggregate: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "aggregate": self.aggregate,
            "components": [item.to_dict() for item in self.components],
        }


@dataclass(frozen=True, slots=True)
class SecondaryBootstrap:
    """Block-local pointwise bootstrap result and rejection audit."""

    status: str
    accepted_replicas: int
    attempts_used: int
    invalid_attempt_count: int
    invalid_attempt_rate: float
    invalid_attempts: tuple[InvalidBootstrapAttempt, ...]
    estimate_intervals: tuple[Interval, ...]
    matched_primary_intervals: tuple[Interval, ...]
    difference_intervals: tuple[Interval, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted_replicas": self.accepted_replicas,
            "attempts_used": self.attempts_used,
            "difference_intervals": [row.to_dict() for row in self.difference_intervals],
            "estimate_intervals": [row.to_dict() for row in self.estimate_intervals],
            "invalid_attempt_count": self.invalid_attempt_count,
            "invalid_attempt_rate": self.invalid_attempt_rate,
            "invalid_attempts": [row.to_dict() for row in self.invalid_attempts],
            "matched_primary_intervals": [
                row.to_dict() for row in self.matched_primary_intervals
            ],
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SecondaryAnalysis:
    """One outcome-independent secondary or one-axis sensitivity estimand."""

    analysis_id: str
    family: str
    status: str
    reason: str | None
    metric_id: str
    matched_primary_metric_id: str | None
    reference_id: str
    matched_primary_reference_id: str | None
    direction: str
    support: tuple[SupportRecord, ...]
    estimate: SecondaryEstimate | None
    matched_primary: SecondaryEstimate | None
    paired_difference: SecondaryEstimate | None
    direction_disagreement: bool | None
    bootstrap: SecondaryBootstrap | None

    def to_dict(self) -> dict[str, object]:
        return {
            "analysis_id": self.analysis_id,
            "bootstrap": None if self.bootstrap is None else self.bootstrap.to_dict(),
            "direction": self.direction,
            "direction_disagreement": self.direction_disagreement,
            "estimate": None if self.estimate is None else self.estimate.to_dict(),
            "family": self.family,
            "matched_primary": (
                None if self.matched_primary is None else self.matched_primary.to_dict()
            ),
            "matched_primary_metric_id": self.matched_primary_metric_id,
            "matched_primary_reference_id": self.matched_primary_reference_id,
            "metric_id": self.metric_id,
            "paired_difference": (
                None if self.paired_difference is None else self.paired_difference.to_dict()
            ),
            "reason": self.reason,
            "reference_id": self.reference_id,
            "status": self.status,
            "support": [row.to_dict() for row in self.support],
        }


@dataclass(frozen=True, slots=True)
class MinKLBranchAnalysis:
    """Conditional descriptive coherence/min-KL correlations for one branch."""

    branch: str
    status: str
    reason: str | None
    support: tuple[SupportRecord, ...]
    estimates: tuple[MetricEstimate, ...]
    ranking: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "branch": self.branch,
            "estimates": [row.to_dict() for row in self.estimates],
            "ranking": list(self.ranking),
            "reason": self.reason,
            "status": self.status,
            "support": [row.to_dict() for row in self.support],
        }


@dataclass(frozen=True, slots=True)
class SecondaryRandomStream:
    """Exact shared five-child random stream identity."""

    numpy_version: str
    bit_generator: str
    seed_sequence_entropy: int
    spawn_order: tuple[str, ...]
    spawn_keys: tuple[tuple[str, tuple[int, ...]], ...]
    dtype: str
    byte_order: str
    framing: str
    full_stream_attempts: int
    full_stream_sha256: str
    checksums: tuple[BootstrapChecksum, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "bit_generator": self.bit_generator,
            "byte_order": self.byte_order,
            "checksums": [row.to_dict() for row in self.checksums],
            "dtype": self.dtype,
            "framing": self.framing,
            "full_stream_attempts": self.full_stream_attempts,
            "full_stream_sha256": self.full_stream_sha256,
            "numpy_version": self.numpy_version,
            "seed_sequence_entropy": self.seed_sequence_entropy,
            "spawn_keys": [
                {"dataset_id": dataset_id, "spawn_key": list(spawn_key)}
                for dataset_id, spawn_key in self.spawn_keys
            ],
            "spawn_order": list(self.spawn_order),
        }


@dataclass(frozen=True, slots=True)
class SecondaryStatisticsResult:
    """Immutable canonical complete D-149 secondary statistics result."""

    schema_version: str
    primary_extractor: str
    status: str
    reason: str | None
    primary_statistics_sha256: str
    source_bindings: tuple[SecondarySourceBinding, ...]
    document_bindings: tuple[DocumentBinding, ...]
    random_stream: SecondaryRandomStream
    metric_sensitivities: tuple[SecondaryAnalysis, ...]
    chain_reference_sensitivities: tuple[SecondaryAnalysis, ...]
    fisher_z_sensitivities: tuple[SecondaryAnalysis, ...]
    secondary_benchmarks: tuple[SecondaryAnalysis, ...]
    diversity_sensitivities: tuple[SecondaryAnalysis, ...]
    wikiref: tuple[SecondaryAnalysis, ...]
    wikiref_ranking: tuple[str, ...]
    min_kl: tuple[MinKLBranchAnalysis, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "chain_reference_sensitivities": [
                row.to_dict() for row in self.chain_reference_sensitivities
            ],
            "diversity_sensitivities": [
                row.to_dict() for row in self.diversity_sensitivities
            ],
            "document_bindings": [row.to_dict() for row in self.document_bindings],
            "fisher_z_sensitivities": [
                row.to_dict() for row in self.fisher_z_sensitivities
            ],
            "metric_sensitivities": [
                row.to_dict() for row in self.metric_sensitivities
            ],
            "min_kl": [row.to_dict() for row in self.min_kl],
            "primary_extractor": self.primary_extractor,
            "primary_statistics_sha256": self.primary_statistics_sha256,
            "random_stream": self.random_stream.to_dict(),
            "reason": self.reason,
            "schema_version": self.schema_version,
            "secondary_benchmarks": [
                row.to_dict() for row in self.secondary_benchmarks
            ],
            "source_bindings": [row.to_dict() for row in self.source_bindings],
            "status": self.status,
            "wikiref": [row.to_dict() for row in self.wikiref],
            "wikiref_ranking": list(self.wikiref_ranking),
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


def analyze_secondary_statistics(
    *,
    model_scores: Mapping[str, Mapping[str, Mapping[int, ModelScoreResult]]],
    validation_perplexities: Mapping[
        str, Mapping[str, Mapping[int, ValidationPerplexityResult]]
    ],
    chain_scores: Mapping[
        str, Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]]
    ],
    min_kl_scores: Mapping[
        str, Mapping[str, Mapping[str, Mapping[int, MinKLScoreResult]]]
    ],
    validation_document_ids: Mapping[str, Sequence[str]],
    primary_extractor: str,
    primary_statistics: PrimaryStatisticsResult,
    trusted_primary_statistics_sha256: str,
    trusted_source_bindings: Sequence[SecondarySourceBinding],
    bound_primary_statistics: bool = False,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> SecondaryStatisticsResult:
    """Compute the complete outcome-independent D-121 secondary layer."""

    if analysis_context == D255_ANALYSIS_CONTEXT:
        raise ValueError("D255 is limited to LabelITAR reference statistics")

    if type(bound_primary_statistics) is not bool:
        raise TypeError("bound_primary_statistics must be boolean")
    if bound_primary_statistics and analysis_context not in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT):
        raise ValueError("bound primary reuse is limited to D200 evaluations or D214 evaluations")
    if primary_extractor not in PRIMARY_EXTRACTORS:
        raise ValueError("primary_extractor must be global or tfidf")
    if analysis_context in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT) and primary_extractor != "tfidf":
        raise ValueError(f"{'D214' if analysis_context == D214_ANALYSIS_CONTEXT else 'D200'} primary extractor must be tfidf")
    documents = _secondary_documents(validation_document_ids, analysis_context=analysis_context)
    models, perplexities, chains, min_kls, bindings = _secondary_sources(
        model_scores,
        validation_perplexities,
        chain_scores,
        min_kl_scores,
        documents,
        trusted_source_bindings,
        analysis_context=analysis_context,
    )
    primary_digest = _sha256_value(
        trusted_primary_statistics_sha256, "trusted primary statistics SHA-256"
    )
    if type(primary_statistics) is not PrimaryStatisticsResult:
        raise TypeError("primary_statistics must be PrimaryStatisticsResult")
    if sha256(primary_statistics.canonical_bytes).hexdigest() != primary_digest:
        raise ValueError("primary statistics differs from trusted SHA-256")
    primary_bindings = tuple(
        SourceBinding(
            binding.dataset_id,
            binding.configuration,
            binding.seed,
            binding.model_score_sha256,
            getattr(binding, f"{primary_extractor.replace('-', '_')}_chain_score_sha256"),
        )
        for binding in bindings
        if binding.dataset_id in analysis_context.primary_dataset_ids
    )
    if primary_statistics.schema_version != analysis_context.primary_schema:
        raise ValueError("primary statistics analysis context differs")
    if bound_primary_statistics:
        if canonical_json_bytes([row.to_dict() for row in primary_statistics.source_bindings]) != canonical_json_bytes(
            [row.to_dict() for row in primary_bindings]
        ):
            raise ValueError("bound primary source bindings differ")
        expected_documents = tuple(
            DocumentBinding(dataset_id, len(documents[dataset_id]),
                            sha256(canonical_json_bytes(list(documents[dataset_id]))).hexdigest())
            for dataset_id in analysis_context.primary_dataset_ids
        )
        if (canonical_json_bytes([row.to_dict() for row in primary_statistics.document_bindings])
                != canonical_json_bytes([row.to_dict() for row in expected_documents])
                or primary_statistics.primary_extractor != primary_extractor):
            raise ValueError("bound primary document bindings or extractor differ")
        core_models = {dataset_id: models[dataset_id] for dataset_id in analysis_context.primary_dataset_ids}
        core_chains = {dataset_id: chains[primary_extractor][dataset_id]
                       for dataset_id in analysis_context.primary_dataset_ids}
        support, selected = _support(core_models, core_chains, analysis_context=analysis_context)
        if any(row.complete_count < MIN_DATASET_MODELS
               or any(count < MIN_CONFIGURATION_SEEDS for _, count in row.configuration_counts)
               for row in support):
            point_status, estimates, ranking = SUPPORT_ONLY_REVIEW, (), ()
        else:
            estimates = _observed_estimates(core_models, core_chains, selected,
                                            analysis_context=analysis_context)
            point_status = OBSERVED_COMPONENT_UNAVAILABLE if any(row.bar_rho is None for row in estimates) else VALID
            ranking = () if point_status != VALID else tuple(
                row.metric_id for row in sorted(estimates, key=lambda row: (-row.bar_rho, row.metric_id))
            )
        if (canonical_json_bytes([row.to_dict() for row in primary_statistics.support])
                != canonical_json_bytes([row.to_dict() for row in support])
                or canonical_json_bytes([row.to_dict() for row in primary_statistics.estimates])
                != canonical_json_bytes([row.to_dict() for row in estimates])
                or primary_statistics.ranking != ranking or primary_statistics.point_estimate_status != point_status):
            raise ValueError("bound primary point estimates or support differ from sources")
        if point_status != VALID:
            expected_terminal = _base_result(
                primary_extractor, point_status,
                NOT_RUN if point_status == SUPPORT_ONLY_REVIEW else OBSERVED_COMPONENT_UNAVAILABLE,
                NOT_RUN, support, estimates, ranking, primary_bindings, expected_documents,
                analysis_context=analysis_context,
            )
            if primary_statistics.canonical_bytes != expected_terminal.canonical_bytes:
                raise ValueError("bound primary terminal inference state differs from sources")
        validated_primary = primary_statistics
    else:
        validated_primary = validate_primary_statistics_payload(
            primary_statistics.to_dict(),
            model_scores={dataset_id: model_scores[dataset_id] for dataset_id in analysis_context.primary_dataset_ids},
            chain_scores={
                dataset_id: chain_scores[primary_extractor][dataset_id]
                for dataset_id in analysis_context.primary_dataset_ids
            },
            validation_document_ids={
                dataset_id: documents[dataset_id] for dataset_id in analysis_context.primary_dataset_ids
            },
            primary_extractor=primary_extractor,
            trusted_source_bindings=primary_bindings,
            analysis_context=analysis_context,
        )
    if validated_primary.canonical_bytes != primary_statistics.canonical_bytes:
        raise ValueError("primary statistics differs from independently recomputed result")

    chain_statistics, perplexity_statistics, random_stream = (
        _prepare_secondary_bootstrap_statistics(
            chains, perplexities, documents, primary_extractor,
            analysis_context=analysis_context,
        )
    )
    rho_cache: dict[tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    document_bindings = tuple(
        DocumentBinding(
            dataset_id,
            len(documents[dataset_id]),
            sha256(canonical_json_bytes(list(documents[dataset_id]))).hexdigest(),
        )
        for dataset_id in analysis_context.spawn_dataset_ids
    )
    if primary_statistics.point_estimate_status != VALID:
        blocks = ((), (), (), (), (), (), (), ())
        if analysis_context in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT):
            reason = f"PRIMARY_POINT_ESTIMATE:{primary_statistics.point_estimate_status}"
            def not_run(
                analysis_id: str, family: str, metric_id: str,
                matched_id: str | None = None, reference_id: str | None = None,
                matched_reference_id: str | None = None,
            ) -> SecondaryAnalysis:
                return SecondaryAnalysis(
                    analysis_id, family, NOT_RUN, reason, metric_id, matched_id,
                    reference_id or f"{primary_extractor}:chain_micro",
                    None if matched_id is None else (matched_reference_id or f"{primary_extractor}:chain_micro"),
                    _observation(models[analysis_context.primary_dataset_ids[0]][0], metric_id).direction,
                    (), None, None, None, None, None,
                )
            metric_rows = tuple(not_run(f"metric:{metric}", "metric_sensitivity", metric, matched)
                                for metric, matched in METRIC_SENSITIVITY_PAIRS)
            reference_rows = tuple(not_run(f"chain_reference:{axis}:{metric}",
                                          "chain_reference_sensitivity", metric, metric, reference)
                                   for axis, reference in (("document_macro", "tfidf:document_macro"),
                                                           ("per_label_reference", "per-label:chain_micro"),
                                                           ("tfidf_reference", "global:chain_micro"))
                                   for metric in CONFIRMATORY_METRIC_IDS)
            fisher_rows = tuple(not_run(f"fisher_z:{metric}", "fisher_z_sensitivity", metric, metric,
                                       "tfidf:chain_micro:fisher_z", "tfidf:chain_micro:arithmetic")
                                for metric in CONFIRMATORY_METRIC_IDS)
            benchmark_rows = tuple(not_run(f"benchmark:{metric}", "secondary_benchmark", metric)
                                   for metric in ("validation_perplexity", "topic_diversity_nearest_js"))
            diversity_rows = tuple(not_run(f"diversity:{metric}", "diversity_sensitivity", metric, matched)
                                   for metric, matched in DIVERSITY_SENSITIVITY_PAIRS)
            wikiref_rows = tuple(not_run(f"wikiref:{metric}", "wikiref_sensitivity", metric)
                                 for metric in CONFIRMATORY_METRIC_IDS
                                 if "wikiref" in analysis_context.spawn_dataset_ids)
            blocks = (metric_rows, reference_rows, fisher_rows, benchmark_rows, diversity_rows,
                      wikiref_rows, (), tuple(_min_kl_analysis(branch, models, min_kls,
                                                              analysis_context=analysis_context)
                                             for branch in MIN_KL_BRANCHES))
        return SecondaryStatisticsResult(
            analysis_context.secondary_schema,
            primary_extractor,
            NOT_RUN,
            f"PRIMARY_POINT_ESTIMATE:{primary_statistics.point_estimate_status}",
            primary_digest,
            bindings,
            document_bindings,
            random_stream,
            *blocks,
        )

    metric_rows: dict[str, SecondaryAnalysis] = {}
    for axis_id, pairs in (
        *(
            (
                f"standard_top{cutoff}",
                tuple(
                    pair
                    for pair in METRIC_SENSITIVITY_PAIRS
                    if pair[0].endswith(f"top{cutoff}")
                ),
            )
            for cutoff in (20, 50, 100)
        ),
        ("phi_weighted", METRIC_SENSITIVITY_PAIRS[-2:]),
    ):
        support = _joint_static_support(
            dataset_ids=analysis_context.primary_dataset_ids,
            metric_ids=tuple(metric_id for pair in pairs for metric_id in pair),
            reference_specs=((primary_extractor, "chain_micro"),),
            models=models,
            chains=chains,
            chain_statistics=chain_statistics,
        )
        pending = tuple(
            _static_metric_analysis(
                analysis_id=f"metric:{metric_id}",
                family="metric_sensitivity",
                metric_id=metric_id,
                matched_metric_id=matched_metric_id,
                dataset_ids=analysis_context.primary_dataset_ids,
                reference_extractor=primary_extractor,
                matched_reference_extractor=primary_extractor,
                models=models,
                chains=chains,
                chain_statistics=chain_statistics,
                rho_cache=rho_cache,
                support_override=support,
            )
            for metric_id, matched_metric_id in pairs
        )
        for row in _finalize_secondary_block(pending, f"metric:{axis_id}"):
            metric_rows[row.metric_id] = row
    metric_sensitivities = tuple(
        metric_rows[metric_id] for metric_id, _ in METRIC_SENSITIVITY_PAIRS
    )
    chain_reference_sensitivities = _chain_reference_analyses(
        models, chains, chain_statistics, rho_cache, primary_extractor,
        analysis_context=analysis_context,
    )
    fisher_support = _joint_static_support(
        dataset_ids=analysis_context.primary_dataset_ids,
        metric_ids=CONFIRMATORY_METRIC_IDS,
        reference_specs=((primary_extractor, "chain_micro"),),
        models=models,
        chains=chains,
        chain_statistics=chain_statistics,
    )
    fisher = _finalize_secondary_block(
        tuple(
            _fisher_analysis(
                metric_id,
                models,
                chains,
                chain_statistics,
                rho_cache,
                primary_extractor,
                fisher_support,
                analysis_context=analysis_context,
            )
            for metric_id in CONFIRMATORY_METRIC_IDS
        ),
        "fisher_z",
    )
    perplexity_pending = _perplexity_analysis(
        perplexities,
        chains,
        perplexity_statistics,
        chain_statistics,
        rho_cache,
        primary_extractor,
        analysis_context=analysis_context,
    )
    diversity_benchmark_pending = _static_metric_analysis(
        analysis_id="benchmark:topic_diversity_nearest_js",
        family="secondary_benchmark",
        metric_id="topic_diversity_nearest_js",
        matched_metric_id=None,
        dataset_ids=analysis_context.primary_dataset_ids,
        reference_extractor=primary_extractor,
        matched_reference_extractor=None,
        models=models,
        chains=chains,
        chain_statistics=chain_statistics,
        rho_cache=rho_cache,
    )
    benchmarks = (
        _finalize_secondary_block(
            (perplexity_pending,), perplexity_pending.analysis.analysis_id
        )[0],
        _finalize_secondary_block(
            (diversity_benchmark_pending,),
            diversity_benchmark_pending.analysis.analysis_id,
        )[0],
    )
    diversity_rows: list[SecondaryAnalysis] = []
    for metric_id, matched_metric_id in DIVERSITY_SENSITIVITY_PAIRS:
        pending = _static_metric_analysis(
            analysis_id=f"diversity:{metric_id}",
            family="diversity_sensitivity",
            metric_id=metric_id,
            matched_metric_id=matched_metric_id,
            dataset_ids=analysis_context.primary_dataset_ids,
            reference_extractor=primary_extractor,
            matched_reference_extractor=primary_extractor,
            models=models,
            chains=chains,
            chain_statistics=chain_statistics,
            rho_cache=rho_cache,
        )
        diversity_rows.append(
            _finalize_secondary_block((pending,), pending.analysis.analysis_id)[0]
        )
    diversity = tuple(diversity_rows)
    wikiref_support = _joint_static_support(
        dataset_ids=("wikiref",),
        metric_ids=CONFIRMATORY_METRIC_IDS,
        reference_specs=((primary_extractor, "chain_micro"),),
        models=models,
        chains=chains,
        chain_statistics=chain_statistics,
    ) if "wikiref" in analysis_context.spawn_dataset_ids else ()
    wikiref = _finalize_secondary_block(tuple(
        _static_metric_analysis(
            analysis_id=f"wikiref:{metric_id}",
            family="wikiref_sensitivity",
            metric_id=metric_id,
            matched_metric_id=None,
            dataset_ids=("wikiref",),
            reference_extractor=primary_extractor,
            matched_reference_extractor=None,
            models=models,
            chains=chains,
            chain_statistics=chain_statistics,
            rho_cache=rho_cache,
            aggregate=False,
            support_override=wikiref_support,
        )
        for metric_id in CONFIRMATORY_METRIC_IDS
        if "wikiref" in analysis_context.spawn_dataset_ids
    ), "wikiref")
    wikiref_ranking = (
        tuple(
            row.metric_id
            for row in sorted(
                wikiref,
                key=lambda row: (-row.estimate.components[0].rho, row.metric_id),  # type: ignore[union-attr,operator]
            )
        )
        if all(
            row.status == VALID
            and row.estimate is not None
            and row.estimate.components[0].rho is not None
            for row in wikiref
        )
        else ()
    )
    min_kl = tuple(
        _min_kl_analysis(branch, models, min_kls, analysis_context=analysis_context) for branch in MIN_KL_BRANCHES
    )
    return SecondaryStatisticsResult(
        analysis_context.secondary_schema,
        primary_extractor,
        VALID,
        None,
        primary_digest,
        bindings,
        document_bindings,
        random_stream,
        metric_sensitivities,
        chain_reference_sensitivities,
        fisher,
        benchmarks,
        diversity,
        wikiref,
        wikiref_ranking,
        min_kl,
    )


def analyze_validation_perplexity_benchmark(
    *,
    validation_perplexities: Mapping[
        str, Mapping[str, Mapping[int, ValidationPerplexityResult]]
    ],
    chain_scores: Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]],
    validation_document_ids: Mapping[str, Sequence[str]],
    trusted_source_bindings: Sequence[Mapping[str, object]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> dict[str, object]:
    """Compute only D-121 validation perplexity against accepted TF-IDF micro.

    Bind all 120 independently accepted evidence slots, then estimate the
    four-core benchmark using the unchanged five-dataset random stream.
    Historic MODEL_SCORE observations are neither consumed nor rewritten.
    """

    if analysis_context == D255_ANALYSIS_CONTEXT:
        raise ValueError("D255 is limited to LabelITAR reference statistics")

    documents = _secondary_documents(validation_document_ids, analysis_context=analysis_context)
    for name, source in (
        ("validation_perplexities", validation_perplexities),
        ("chain_scores", chain_scores),
    ):
        if not isinstance(source, Mapping) or tuple(source) != analysis_context.spawn_dataset_ids:
            raise ValueError(f"{name} must use the exact five-dataset order")
    if isinstance(trusted_source_bindings, (str, bytes)) or not isinstance(
        trusted_source_bindings, Sequence
    ):
        raise TypeError("trusted_source_bindings must be an ordered sequence")
    slots = tuple(
        (dataset_id, configuration, seed)
        for dataset_id in analysis_context.spawn_dataset_ids
        for configuration in CANDIDATE_IDS
        for seed in SEEDS
    )
    if len(trusted_source_bindings) != len(slots):
        raise ValueError("trusted benchmark source binding inventory differs")
    binding_keys = {
        "dataset_id",
        "configuration",
        "seed",
        "validation_perplexity_sha256",
        "tfidf_chain_score_sha256",
    }
    bindings: list[dict[str, object]] = []
    perplexities: dict[str, tuple[ValidationPerplexityResult, ...]] = {}
    chains: dict[str, tuple[ChainScoreResult, ...]] = {}
    for dataset_id in analysis_context.spawn_dataset_ids:
        sources = (validation_perplexities[dataset_id], chain_scores[dataset_id])
        if any(
            not isinstance(source, Mapping) or tuple(source) != CANDIDATE_IDS
            for source in sources
        ):
            raise ValueError("benchmark sources must use exact configuration order")
        dataset_perplexities: list[ValidationPerplexityResult] = []
        dataset_chains: list[ChainScoreResult] = []
        for configuration in CANDIDATE_IDS:
            if any(
                not isinstance(source[configuration], Mapping)
                or tuple(source[configuration]) != SEEDS
                or any(type(seed) is not int for seed in source[configuration])
                for source in sources
            ):
                raise ValueError("benchmark sources must use exact seed order")
            for seed in SEEDS:
                binding = trusted_source_bindings[len(bindings)]
                if not isinstance(binding, Mapping) or set(binding) != binding_keys:
                    raise ValueError("trusted benchmark source binding fields differ")
                if (
                    type(binding["dataset_id"]) is not str
                    or type(binding["configuration"]) is not str
                    or type(binding["seed"]) is not int
                    or (binding["dataset_id"], binding["configuration"], binding["seed"])
                    != (dataset_id, configuration, seed)
                ):
                    raise ValueError("trusted benchmark source binding slot identity differs")
                perplexity = validation_perplexities[dataset_id][configuration][seed]
                chain = chain_scores[dataset_id][configuration][seed]
                _validate_perplexity_evidence(
                    perplexity, documents[dataset_id], allow_native_value_missing=True
                )
                _validate_chain_source(chain, dataset_id, "tfidf", documents[dataset_id])
                for payload, key in (
                    (perplexity, "validation_perplexity_sha256"),
                    (chain, "tfidf_chain_score_sha256"),
                ):
                    digest = _sha256_value(binding[key], "trusted benchmark source SHA-256")
                    if sha256(payload.canonical_bytes).hexdigest() != digest:
                        raise ValueError("benchmark source differs from trusted source binding")
                bindings.append(dict(binding))
                dataset_perplexities.append(perplexity)
                dataset_chains.append(chain)
        perplexities[dataset_id] = tuple(dataset_perplexities)
        chains[dataset_id] = tuple(dataset_chains)
    chain_statistics, perplexity_statistics, stream = (
        _prepare_secondary_bootstrap_statistics(
            {"tfidf": chains},
            perplexities,
            documents,
            "tfidf",
            validation_perplexity_only=True,
            analysis_context=analysis_context,
        )
    )
    pending = _perplexity_analysis(
        perplexities,
        {"tfidf": chains},
        perplexity_statistics,
        chain_statistics,
        {},
        "tfidf",
        analysis_context=analysis_context,
    )
    analysis = _finalize_secondary_block((pending,), pending.analysis.analysis_id)[0]
    return {
        "schema_version": ("intracoh-validation-perplexity-benchmark-d200-v1"
                           if analysis_context == D200_ANALYSIS_CONTEXT
                           else "intracoh-validation-perplexity-benchmark-v1"),
        "primary_extractor": "tfidf",
        "analysis": analysis.to_dict(),
        "random_stream": stream.to_dict(),
        "source_bindings": bindings,
        "document_bindings": [
            DocumentBinding(
                dataset_id,
                len(documents[dataset_id]),
                sha256(canonical_json_bytes(list(documents[dataset_id]))).hexdigest(),
            ).to_dict()
            for dataset_id in analysis_context.spawn_dataset_ids
        ],
    }


def validate_validation_perplexity_benchmark_payload(
    value: Mapping[str, object],
    **sources: object,
) -> dict[str, object]:
    """Independently recompute only the benchmark and compare canonical JSON."""

    if not isinstance(value, Mapping):
        raise ValueError("validation perplexity benchmark payload must be an object")
    expected = analyze_validation_perplexity_benchmark(**sources)  # type: ignore[arg-type]
    try:
        observed = canonical_json_bytes(value)
    except (TypeError, ValueError) as error:
        raise ValueError("benchmark payload is not canonical JSON") from error
    if observed != canonical_json_bytes(expected):
        raise ValueError("benchmark payload differs from recomputed sources")
    return expected


def validate_secondary_statistics_payload(
    value: Mapping[str, object],
    **sources: object,
) -> SecondaryStatisticsResult:
    """Independently recompute D-149 and byte-compare canonical JSON."""

    if not isinstance(value, Mapping):
        raise ValueError("secondary statistics payload must be an object")
    expected = analyze_secondary_statistics(**sources)  # type: ignore[arg-type]
    try:
        observed = canonical_json_bytes(value)
    except (TypeError, ValueError) as error:
        raise ValueError("secondary statistics payload is not canonical JSON") from error
    if observed != expected.canonical_bytes:
        raise ValueError("secondary statistics payload differs from recomputed sources")
    return expected


def _secondary_documents(
    value: Mapping[str, Sequence[str]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> dict[str, tuple[str, ...]]:
    if type(analysis_context) is not AnalysisContext:
        raise TypeError("analysis_context must be AnalysisContext")
    if not isinstance(value, Mapping) or tuple(value) != analysis_context.spawn_dataset_ids:
        raise ValueError("validation_document_ids must use the exact five-dataset order")
    result: dict[str, tuple[str, ...]] = {}
    for dataset_id in analysis_context.spawn_dataset_ids:
        rows = value[dataset_id]
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise TypeError("validation document IDs must be sequences")
        identifiers = tuple(rows)
        if (
            not identifiers
            or any(type(item) is not str or not item for item in identifiers)
            or len(set(identifiers)) != len(identifiers)
        ):
            raise ValueError("validation document IDs must be unique non-empty strings")
        result[dataset_id] = identifiers
    return result


def _secondary_sources(
    model_scores: Mapping[str, Mapping[str, Mapping[int, ModelScoreResult]]],
    validation_perplexities: Mapping[
        str, Mapping[str, Mapping[int, ValidationPerplexityResult]]
    ],
    chain_scores: Mapping[
        str, Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]]
    ],
    min_kl_scores: Mapping[
        str, Mapping[str, Mapping[str, Mapping[int, MinKLScoreResult]]]
    ],
    documents: Mapping[str, tuple[str, ...]],
    trusted_source_bindings: Sequence[SecondarySourceBinding],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[
    dict[str, tuple[ModelScoreResult, ...]],
    dict[str, tuple[ValidationPerplexityResult, ...]],
    dict[str, dict[str, tuple[ChainScoreResult, ...]]],
    dict[str, dict[str, tuple[MinKLScoreResult, ...]]],
    tuple[SecondarySourceBinding, ...],
]:
    extended = analysis_context in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT)
    for name, value, expected in (
        ("model_scores", model_scores, analysis_context.spawn_dataset_ids),
        ("validation_perplexities", validation_perplexities, analysis_context.spawn_dataset_ids),
        ("chain_scores", chain_scores, SECONDARY_CHAIN_EXTRACTORS),
        ("min_kl_scores", min_kl_scores, MIN_KL_BRANCHES),
    ):
        if not isinstance(value, Mapping) or (
            tuple(value) != expected
            and not (extended and name in ("chain_scores", "min_kl_scores")
                     and tuple(value) == tuple(key for key in expected if key in value))
        ):
            raise ValueError(f"{name} must use the exact ordered inventory")
    for extractor in SECONDARY_CHAIN_EXTRACTORS:
        available = chain_scores.get(extractor, {})
        expected = analysis_context.spawn_dataset_ids if extractor == "tfidf" else tuple(
            dataset_id for dataset_id in analysis_context.spawn_dataset_ids if dataset_id in available
        )
        if (not isinstance(available, Mapping) or tuple(available) != expected
                or any(dataset_id not in SPAWN_DATASET_IDS for dataset_id in available)
                and extractor != "tfidf"):
            raise ValueError("chain source dataset inventory differs")
    for branch in MIN_KL_BRANCHES:
        available = min_kl_scores.get(branch, {})
        if not isinstance(available, Mapping) or any(
            dataset_id not in analysis_context.spawn_dataset_ids for dataset_id in available
        ) or (analysis_context == D214_ANALYSIS_CONTEXT
              and any(dataset_id not in SPAWN_DATASET_IDS for dataset_id in available)):
            raise ValueError("min-KL source dataset inventory differs")
    if isinstance(trusted_source_bindings, (str, bytes)) or not isinstance(
        trusted_source_bindings, Sequence
    ):
        raise TypeError("trusted_source_bindings must be an ordered sequence")
    bindings = tuple(trusted_source_bindings)
    slots = tuple(
        (dataset_id, configuration, seed)
        for dataset_id in analysis_context.spawn_dataset_ids
        for configuration in CANDIDATE_IDS
        for seed in SEEDS
    )
    if len(bindings) != len(slots):
        raise ValueError("trusted secondary source binding inventory differs")

    models: dict[str, tuple[ModelScoreResult, ...]] = {}
    perplexities: dict[str, tuple[ValidationPerplexityResult, ...]] = {}
    chains = {extractor: {} for extractor in SECONDARY_CHAIN_EXTRACTORS}
    min_kls = {branch: {} for branch in MIN_KL_BRANCHES}
    for dataset_index, dataset_id in enumerate(analysis_context.spawn_dataset_ids):
        extractors = tuple(extractor for extractor in SECONDARY_CHAIN_EXTRACTORS
                           if dataset_id in chain_scores.get(extractor, {}))
        branches = tuple(branch for branch in MIN_KL_BRANCHES
                         if dataset_id in min_kl_scores.get(branch, {}))
        if not extended and (extractors != SECONDARY_CHAIN_EXTRACTORS or branches != MIN_KL_BRANCHES):
            raise ValueError("historical reference source inventory differs")
        sources_for_dataset: list[Mapping[str, Mapping[int, object]]] = [
            model_scores[dataset_id],
            validation_perplexities[dataset_id],
            *(chain_scores[extractor][dataset_id] for extractor in extractors),
            *(min_kl_scores[branch][dataset_id] for branch in branches),
        ]
        if any(
            not isinstance(source, Mapping) or tuple(source) != CANDIDATE_IDS
            for source in sources_for_dataset
        ):
            raise ValueError("secondary sources must use exact configuration order")
        dataset_models: list[ModelScoreResult] = []
        dataset_perplexities: list[ValidationPerplexityResult] = []
        dataset_chains = {extractor: [] for extractor in SECONDARY_CHAIN_EXTRACTORS}
        dataset_min_kls = {branch: [] for branch in MIN_KL_BRANCHES}
        for configuration_index, configuration in enumerate(CANDIDATE_IDS):
            if any(
                not isinstance(source[configuration], Mapping)
                or tuple(source[configuration]) != SEEDS
                or any(type(seed) is not int for seed in source[configuration])
                for source in sources_for_dataset
            ):
                raise ValueError("secondary sources must use exact seed order")
            for seed_index, seed in enumerate(SEEDS):
                slot_index = (
                    dataset_index * len(CANDIDATE_IDS) * len(SEEDS)
                    + configuration_index * len(SEEDS)
                    + seed_index
                )
                binding = bindings[slot_index]
                if type(binding) is not SecondarySourceBinding:
                    raise TypeError("trusted source binding must be SecondarySourceBinding")
                if (type(binding.dataset_id) is not str
                        or type(binding.configuration) is not str
                        or type(binding.seed) is not int
                        or (binding.dataset_id, binding.configuration, binding.seed) != (
                            dataset_id, configuration, seed
                        )):
                    raise ValueError("trusted secondary source binding slot identity differs")
                all_digests = (
                    binding.model_score_sha256,
                    binding.validation_perplexity_sha256,
                    binding.global_chain_score_sha256,
                    binding.per_label_chain_score_sha256,
                    binding.tfidf_chain_score_sha256,
                    binding.global_min_kl_score_sha256,
                    binding.per_label_min_kl_score_sha256,
                )
                present = (True, True, *(extractor in extractors for extractor in SECONDARY_CHAIN_EXTRACTORS),
                           *(branch in branches for branch in MIN_KL_BRANCHES))
                if any(digest is not None for digest, exists in zip(all_digests, present, strict=True) if not exists):
                    raise ValueError("absent source must have a null hash")
                digests = tuple(digest for digest, exists in zip(all_digests, present, strict=True) if exists)
                for digest in digests:
                    _sha256_value(digest, "trusted secondary source binding SHA-256")
                model = model_scores[dataset_id][configuration][seed]
                if type(model) is not ModelScoreResult:
                    raise TypeError("model score source must be ModelScoreResult")
                validated_model = validate_model_score_payload(model.to_dict())
                if validated_model.canonical_bytes != model.canonical_bytes:
                    raise ValueError("model score source differs from validated payload")
                perplexity = validation_perplexities[dataset_id][configuration][seed]
                if extended:
                    _validate_perplexity_evidence(perplexity, documents[dataset_id], allow_native_value_missing=True)
                else:
                    _validate_perplexity_source(perplexity, model, documents[dataset_id])
                chain_values = tuple(
                    chain_scores[extractor][dataset_id][configuration][seed]
                    for extractor in extractors
                )
                for extractor, chain in zip(
                    extractors, chain_values, strict=True
                ):
                    _validate_chain_source(chain, dataset_id, extractor, documents[dataset_id])
                min_kl_values = tuple(
                    min_kl_scores[branch][dataset_id][configuration][seed]
                    for branch in branches
                )
                for branch, min_kl in zip(branches, min_kl_values, strict=True):
                    _validate_min_kl_source(min_kl, dataset_id, branch)
                specific_topic_rosters = {
                    tuple(value.specific_topic_ids)
                    for value in (*chain_values, *min_kl_values)
                }
                if len(specific_topic_rosters) != 1:
                    raise ValueError("cross-source specific-topic identity differs")
                identity_fields = (
                    "main_modality",
                    "vocabulary_size",
                    "candidate_dictionary_identity",
                    "candidate_phi_sha256",
                    "candidate_topic_ids",
                    "specific_topic_ids",
                )
                if len(min_kl_values) == 2 and any(
                    getattr(min_kl_values[0], name) != getattr(min_kl_values[1], name)
                    for name in identity_fields
                ):
                    raise ValueError("min-KL cross-branch candidate identity differs")
                payloads = (model, perplexity, *chain_values, *min_kl_values)
                for payload, digest in zip(payloads, digests, strict=True):
                    if sha256(payload.canonical_bytes).hexdigest() != digest:
                        raise ValueError("secondary source differs from trusted source binding")
                dataset_models.append(model)
                dataset_perplexities.append(perplexity)
                for extractor, chain in zip(
                    extractors, chain_values, strict=True
                ):
                    dataset_chains[extractor].append(chain)
                for branch, min_kl in zip(branches, min_kl_values, strict=True):
                    dataset_min_kls[branch].append(min_kl)
        models[dataset_id] = tuple(dataset_models)
        perplexities[dataset_id] = tuple(dataset_perplexities)
        for extractor in extractors:
            chains[extractor][dataset_id] = tuple(dataset_chains[extractor])
        for branch in branches:
            min_kls[branch][dataset_id] = tuple(dataset_min_kls[branch])
            reference_signatures = {
                (
                    row.reference_method_status,
                    row.reference_method_reason,
                    row.reference_dictionary_identity,
                    row.accepted_good_bank_sha256,
                    row.reference_topic_ids,
                )
                for row in dataset_min_kls[branch]
            }
            if len(reference_signatures) != 1:
                raise ValueError("min-KL dataset/branch reference identity differs")
    return models, perplexities, chains, min_kls, bindings


def _sha256_value(value: object, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} differs")
    return value


def _validate_perplexity_source(
    value: ValidationPerplexityResult,
    model: ModelScoreResult,
    document_ids: tuple[str, ...],
) -> None:
    if type(value) is not ValidationPerplexityResult:
        raise TypeError("perplexity source must be ValidationPerplexityResult")
    row = next(
        observation
        for observation in model.observations
        if observation.metric_id == "validation_perplexity"
    )
    if (row.status, row.reason, row.value) != (
        value.status, value.reason, value.perplexity
    ):
        raise ValueError("model-score perplexity differs from perplexity evidence")
    _validate_perplexity_evidence(value, document_ids)


def _validate_perplexity_evidence(
    value: ValidationPerplexityResult, document_ids: tuple[str, ...], *,
    allow_native_value_missing: bool = False,
) -> None:
    """Validate native/document evidence without a historic model-score row."""

    if type(value) is not ValidationPerplexityResult:
        raise TypeError("perplexity source must be ValidationPerplexityResult")
    if type(value.oov_occurrence_count) is not int or value.oov_occurrence_count < 0:
        raise ValueError("perplexity OOV occurrence count differs")
    if (
        type(value.oov_occurrence_rate) is not float
        or not math.isfinite(value.oov_occurrence_rate)
        or not 0.0 <= value.oov_occurrence_rate <= 1.0
    ):
        raise ValueError("perplexity OOV occurrence rate differs")
    zero_iv_ids = value.zero_iv_document_ids
    if (
        type(zero_iv_ids) is not tuple
        or any(type(item) is not str or not item for item in zero_iv_ids)
        or len(set(zero_iv_ids)) != len(zero_iv_ids)
        or tuple(item for item in document_ids if item in set(zero_iv_ids)) != zero_iv_ids
    ):
        raise ValueError("zero-IV document identity differs from canonical documents")
    if type(value.zero_words) is not int or value.zero_words < 0:
        raise ValueError("perplexity zero-word count differs")
    for name in ("raw", "normalizer"):
        aggregate = getattr(value, name)
        if aggregate is not None and (
            type(aggregate) is not float or not math.isfinite(aggregate)
        ):
            raise ValueError(f"perplexity {name} differs")

    derived: float | None = None
    if value.zero_words > 0:
        expected_status = QUALITY_STRUCTURAL_MISSING
        expected_reason = "native_perplexity_has_zero_words"
    elif value.raw is None or value.normalizer is None or value.normalizer <= 0.0:
        expected_status = QUALITY_STRUCTURAL_MISSING
        expected_reason = "native_perplexity_is_not_finite_positive"
    else:
        try:
            derived = math.exp(-value.raw / value.normalizer)
        except OverflowError:
            derived = None
        if derived is None or not math.isfinite(derived) or derived <= 0.0:
            expected_status = QUALITY_STRUCTURAL_MISSING
            expected_reason = "derived_perplexity_is_not_finite_positive"
        elif allow_native_value_missing and (value.status, value.reason) == (
            QUALITY_STRUCTURAL_MISSING, "native_perplexity_is_not_finite_positive"
        ):
            # The payload omits native_value; independent native replay owns
            # this branch, even when raw/normalizer imply a finite value.
            expected_status = QUALITY_STRUCTURAL_MISSING
            expected_reason = "native_perplexity_is_not_finite_positive"
        else:
            expected_status = QUALITY_VALID
            expected_reason = None
    if (value.status, value.reason) != (expected_status, expected_reason):
        raise ValueError("perplexity status or reason differs from native evidence")
    if value.status == QUALITY_STRUCTURAL_MISSING:
        if value.perplexity is not None or value.document_contributions:
            raise ValueError("unavailable perplexity fields differ")
        return
    if (
        type(value.perplexity) is not float
        or not math.isfinite(value.perplexity)
        or value.perplexity <= 0.0
        or derived is None
        or not math.isclose(value.perplexity, derived, rel_tol=1e-7, abs_tol=0.0)
    ):
        raise ValueError("perplexity differs from raw/normalizer")
    contributions = tuple(value.document_contributions)
    if tuple(item.document_id for item in contributions) != document_ids:
        raise ValueError("perplexity document identity or order differs")
    if any(
        type(item.raw) is not float
        or type(item.normalizer) is not float
        or not math.isfinite(item.raw)
        or not math.isfinite(item.normalizer)
        or item.normalizer < 0.0
        or (item.normalizer == 0.0 and item.raw != 0.0)
        for item in contributions
    ):
        raise ValueError("perplexity document contribution differs")
    expected_zero_iv = tuple(
        item.document_id for item in contributions if item.normalizer == 0.0
    )
    if (
        tuple(value.zero_iv_document_ids) != expected_zero_iv
    ):
        raise ValueError("zero-IV document identity differs from canonical contributions")
    if (
        type(value.raw) is not float
        or type(value.normalizer) is not float
        or value.normalizer <= 0.0
        or value.zero_words != 0
    ):
        raise ValueError("valid perplexity aggregate evidence differs")
    raw = math.fsum(item.raw for item in contributions)
    normalizer = math.fsum(item.normalizer for item in contributions)
    if not math.isclose(raw, value.raw, rel_tol=1e-7, abs_tol=0.0) or not math.isclose(
        normalizer, value.normalizer, rel_tol=1e-7, abs_tol=0.0
    ):
        raise ValueError("perplexity document evidence differs from aggregate")
    expected = math.exp(-raw / normalizer)
    if not math.isclose(expected, value.perplexity, rel_tol=1e-7, abs_tol=0.0):
        raise ValueError("perplexity differs from document evidence")


def _validate_min_kl_source(
    value: MinKLScoreResult, dataset_id: str, branch: str
) -> None:
    if type(value) is not MinKLScoreResult:
        raise TypeError("min-KL source must be MinKLScoreResult")
    candidate_topics_valid = (
        bool(value.candidate_topic_ids)
        and all(type(topic_id) is str and bool(topic_id) for topic_id in value.candidate_topic_ids)
        and len(set(value.candidate_topic_ids)) == len(value.candidate_topic_ids)
    )
    specific_topics_valid = (
        all(type(topic_id) is str and bool(topic_id) for topic_id in value.specific_topic_ids)
        and len(set(value.specific_topic_ids)) == len(value.specific_topic_ids)
    )
    candidate_identity_valid = all(
        type(row) is tuple
        and len(row) == 2
        and all(type(item) is str and bool(item) for item in row)
        and row[0] == value.main_modality
        for row in value.candidate_dictionary_identity
    )
    if (
        value.schema_version != MIN_KL_SCORE_SCHEMA
        or value.dataset != dataset_id
        or value.reference_branch != branch
        or value.reference_bank_role != ACCEPTED_GOOD_ROLE
        or value.smoothing_epsilon != SMOOTHING_EPSILON
        or value.tie_tolerance != TIE_TOLERANCE
        or value.logarithm != "natural"
        or type(value.main_modality) is not str
        or not value.main_modality.startswith("@")
        or type(value.vocabulary_size) is not int
        or value.vocabulary_size <= 0
        or len(value.candidate_dictionary_identity) != value.vocabulary_size
        or len(set(value.candidate_dictionary_identity)) != value.vocabulary_size
        or not candidate_identity_valid
        or not candidate_topics_valid
        or not specific_topics_valid
        or len(value.specific_topic_ids) != 20
        or len(set(value.specific_topic_ids)) != 20
        or not set(value.specific_topic_ids).issubset(value.candidate_topic_ids)
        or tuple(row.candidate_topic_id for row in value.topics)
        != value.specific_topic_ids
    ):
        raise ValueError("min-KL identity or fixed contract differs")
    _sha256_value(value.candidate_phi_sha256, "candidate Phi SHA-256")
    if value.reference_method_status == SUCCEEDED:
        reference_topics_valid = (
            all(type(topic_id) is str and bool(topic_id) for topic_id in value.reference_topic_ids)
            and len(set(value.reference_topic_ids)) == len(value.reference_topic_ids)
        )
        if (
            value.reference_method_reason is not None
            or value.status != MIN_KL_VALID
            or value.reason is not None
            or value.reference_dictionary_identity != value.candidate_dictionary_identity
            or not reference_topics_valid
            or value.accepted_good_bank_sha256 is None
            or not value.reference_topic_ids
            or value.valid_topic_count != 20
            or value.topic_denominator != 20
        ):
            raise ValueError("valid min-KL source status differs")
        _sha256_value(value.accepted_good_bank_sha256, "accepted bank SHA-256")
        minima: list[float] = []
        for row in value.topics:
            if (
                type(row.candidate_topic_id) is not str
                or not row.candidate_topic_id
                or row.status != MIN_KL_VALID
                or row.reason is not None
                or type(row.min_kl) is not float
                or not math.isfinite(row.min_kl)
                or row.min_kl < 0.0
                or not row.tied_reference_topic_ids
                or any(
                    type(topic_id) is not str or not topic_id
                    for topic_id in row.tied_reference_topic_ids
                )
                or len(set(row.tied_reference_topic_ids))
                != len(row.tied_reference_topic_ids)
                or tuple(sorted(row.tied_reference_topic_ids))
                != row.tied_reference_topic_ids
                or not set(row.tied_reference_topic_ids).issubset(value.reference_topic_ids)
            ):
                raise ValueError("valid min-KL topic reduction differs")
            minima.append(row.min_kl)
        expected_mean = -math.fsum(minima) / 20
        if value.model_mean_negative_min_kl != (
            0.0 if expected_mean == 0.0 else expected_mean
        ):
            raise ValueError("min-KL model mean differs from topic reductions")
    elif value.reference_method_status == METHOD_UNAVAILABLE:
        if (
            type(value.reference_method_reason) is not str
            or not value.reference_method_reason.strip()
            or value.status != METHOD_UNAVAILABLE
            or value.reason != value.reference_method_reason
            or value.reference_dictionary_identity is not None
            or value.accepted_good_bank_sha256 is not None
            or value.reference_topic_ids
            or value.valid_topic_count != 0
            or value.topic_denominator != 20
            or value.model_mean_negative_min_kl is not None
            or any(
                (row.status, row.reason, row.min_kl, row.tied_reference_topic_ids)
                != (MIN_KL_STRUCTURAL_MISSING, METHOD_UNAVAILABLE, None, ())
                for row in value.topics
            )
        ):
            raise ValueError("unavailable min-KL sentinel differs")
    else:
        raise ValueError("min-KL reference method status differs")


def _chain_reduction_sources(
    chains: tuple[ChainScoreResult, ...],
    document_ids: tuple[str, ...],
    aggregate_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = np.full(len(chains), np.nan, dtype=np.float64)
    numerators = np.zeros((len(document_ids), len(chains)), dtype=np.float64)
    denominators = np.zeros((len(document_ids), len(chains)), dtype=np.int64)
    positions = {document_id: index for index, document_id in enumerate(document_ids)}
    for model_index, chain in enumerate(chains):
        if chain.status != CHAIN_VALID:
            continue
        sums = np.zeros(len(document_ids), dtype=np.float64)
        counts = np.zeros(len(document_ids), dtype=np.int64)
        for row in chain.contributions:
            if row.status == CHAIN_VALID:
                position = positions[row.document_id]
                sums[position] += row.delta  # type: ignore[operator]
                counts[position] += 1
        if aggregate_kind == "chain_micro":
            numerators[:, model_index] = sums
            denominators[:, model_index] = counts
            observed[model_index] = chain.chain_micro_mean  # type: ignore[assignment]
        elif aggregate_kind == "document_macro":
            np.divide(
                sums,
                counts,
                out=numerators[:, model_index],
                where=counts > 0,
            )
            denominators[:, model_index] = counts > 0
            observed[model_index] = chain.document_macro_mean  # type: ignore[assignment]
        else:
            raise ValueError("unsupported chain aggregate kind")
    return observed, numerators, denominators


def _perplexity_reduction_sources(
    values: tuple[ValidationPerplexityResult, ...],
    document_ids: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = np.full(len(values), np.nan, dtype=np.float64)
    raw = np.zeros((len(document_ids), len(values)), dtype=np.float64)
    normalizer = np.zeros((len(document_ids), len(values)), dtype=np.float64)
    for model_index, value in enumerate(values):
        if value.status != QUALITY_VALID:
            continue
        observed[model_index] = -float(value.perplexity)
        raw[:, model_index] = [row.raw for row in value.document_contributions]
        normalizer[:, model_index] = [
            row.normalizer for row in value.document_contributions
        ]
    return observed, raw, normalizer


def _prepare_secondary_bootstrap_statistics(
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    perplexities: Mapping[str, tuple[ValidationPerplexityResult, ...]],
    documents: Mapping[str, tuple[str, ...]],
    primary_extractor: str,
    *,
    validation_perplexity_only: bool = False,
    chain_micro_only: bool = False,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[
    dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    SecondaryRandomStream,
]:
    """Consume each indexed draw once and retain only bootstrap reductions.

    Fixed-size chunking preserves the PCG64 value order and exact stream bytes;
    neither draw nor multiplicity matrices escape a chunk.
    """

    active_dataset_ids = tuple(dataset_id for dataset_id in analysis_context.spawn_dataset_ids
                               if dataset_id in documents)
    chain_sources: dict[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    chain_statistics: dict[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    perplexity_sources: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    perplexity_statistics: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for dataset_id in active_dataset_ids:
        for extractor in SECONDARY_CHAIN_EXTRACTORS:
            if dataset_id not in chains.get(extractor, {}):
                continue
            for aggregate_kind in ("chain_micro", "document_macro"):
                if chain_micro_only and aggregate_kind != "chain_micro":
                    continue
                if validation_perplexity_only and (
                    extractor != primary_extractor
                    or aggregate_kind != "chain_micro"
                    or dataset_id not in analysis_context.primary_dataset_ids
                ):
                    continue
                if aggregate_kind == "document_macro" and (
                    extractor != primary_extractor
                    or dataset_id not in analysis_context.primary_dataset_ids
                ):
                    continue
                key = (extractor, dataset_id, aggregate_kind)
                source = _chain_reduction_sources(
                    chains[extractor][dataset_id],
                    documents[dataset_id],
                    aggregate_kind,
                )
                chain_sources[key] = source
                chain_statistics[key] = (
                    source[0],
                    np.full(
                        (BOOTSTRAP_MAX_ATTEMPTS, len(source[0])),
                        np.nan,
                        dtype=np.float64,
                    ),
                    np.ones(
                        (BOOTSTRAP_MAX_ATTEMPTS, len(source[0])), dtype=bool
                    ),
                )
        if dataset_id in analysis_context.primary_dataset_ids and dataset_id in perplexities:
            source = _perplexity_reduction_sources(
                perplexities[dataset_id], documents[dataset_id]
            )
            perplexity_sources[dataset_id] = source
            perplexity_statistics[dataset_id] = (
                source[0],
                np.full(
                    (BOOTSTRAP_MAX_ATTEMPTS, len(source[0])),
                    np.nan,
                    dtype=np.float64,
                ),
                np.ones((BOOTSTRAP_MAX_ATTEMPTS, len(source[0])), dtype=bool),
            )

    children = _bootstrap_children(analysis_context)
    generators = {
        dataset_id: np.random.Generator(np.random.PCG64(child))
        for dataset_id, child in zip(analysis_context.spawn_dataset_ids, children, strict=True)
    }
    hashes = {dataset_id: sha256() for dataset_id in active_dataset_ids}
    full_hash = sha256()
    chunk_size = 64
    for start in range(0, BOOTSTRAP_MAX_ATTEMPTS, chunk_size):
        stop = min(start + chunk_size, BOOTSTRAP_MAX_ATTEMPTS)
        count = stop - start
        chunk_draws: dict[str, np.ndarray] = {}
        for dataset_id in active_dataset_ids:
            size = len(documents[dataset_id])
            draw = generators[dataset_id].integers(
                0,
                size,
                size=(count, size),
                dtype=np.int64,
                endpoint=False,
            )
            chunk_draws[dataset_id] = draw
            hashes[dataset_id].update(
                np.asarray(draw, dtype="<i8").tobytes(order="C")
            )
        for attempt_offset in range(count):
            for dataset_id in active_dataset_ids:
                full_hash.update(
                    np.asarray(
                        chunk_draws[dataset_id][attempt_offset], dtype="<i8"
                    ).tobytes(order="C")
                )
        for dataset_id in active_dataset_ids:
            size = len(documents[dataset_id])
            multiplicities = np.zeros((count, size), dtype=np.int64)
            np.add.at(
                multiplicities,
                (np.repeat(np.arange(count), size), chunk_draws[dataset_id].ravel()),
                1,
            )
            for key, (observed, numerator_source, denominator_source) in chain_sources.items():
                if key[1] != dataset_id:
                    continue
                _, replicas, zero_support = chain_statistics[key]
                numerators = multiplicities @ numerator_source
                denominators = multiplicities @ denominator_source
                zero_support[start:stop] = denominators == 0
                np.divide(
                    numerators,
                    denominators,
                    out=replicas[start:stop],
                    where=denominators > 0,
                )
                zero_support[start:stop, ~np.isfinite(observed)] = True
            if dataset_id in analysis_context.primary_dataset_ids and dataset_id in perplexities:
                observed, raw_source, normalizer_source = perplexity_sources[dataset_id]
                _, replicas, zero_normalizer = perplexity_statistics[dataset_id]
                raw = multiplicities @ raw_source
                normalizer = multiplicities @ normalizer_source
                zero_normalizer[start:stop] = normalizer == 0.0
                valid = normalizer > 0.0
                replicas[start:stop][valid] = -np.exp(
                    -raw[valid] / normalizer[valid]
                )
                zero_normalizer[start:stop, ~np.isfinite(observed)] = True

    stream = SecondaryRandomStream(
        np.__version__,
        "PCG64",
        BOOTSTRAP_SEED,
        analysis_context.spawn_dataset_ids,
        tuple(
            (dataset_id, tuple(child.spawn_key))
            for dataset_id, child in zip(analysis_context.spawn_dataset_ids, children, strict=True)
        ),
        "int64",
        "little-endian",
        "attempt-major/dataset-order/raw-fixed-length",
        BOOTSTRAP_MAX_ATTEMPTS,
        full_hash.hexdigest(),
        tuple(
            BootstrapChecksum(
                dataset_id, tuple(child.spawn_key), hashes[dataset_id].hexdigest()
            )
            for dataset_id, child in zip(analysis_context.spawn_dataset_ids, children, strict=True)
            if dataset_id in documents
        ),
    )
    return chain_statistics, perplexity_statistics, stream


def _model_ids() -> tuple[str, ...]:
    return tuple(
        f"{configuration}/seed-{seed}"
        for configuration in CANDIDATE_IDS
        for seed in SEEDS
    )


def _observation(model: ModelScoreResult, metric_id: str):
    if metric_id not in MODEL_SCORE_METRIC_IDS:
        raise ValueError(f"unsupported model-score metric: {metric_id}")
    return model.observations[MODEL_SCORE_METRIC_IDS.index(metric_id)]


def _oriented_values(
    models: tuple[ModelScoreResult, ...], metric_id: str
) -> tuple[np.ndarray, str, tuple[str, ...]]:
    rows = tuple(_observation(model, metric_id) for model in models)
    directions = {row.direction for row in rows}
    if len(directions) != 1 or directions.pop() not in ("maximize", "minimize"):
        raise ValueError("model-score metric directions differ")
    direction = rows[0].direction
    values = np.full(len(rows), np.nan, dtype=np.float64)
    reasons: list[str] = []
    for index, row in enumerate(rows):
        if row.status == MODEL_VALID and row.value is not None and math.isfinite(row.value):
            values[index] = row.value if direction == "maximize" else -row.value
            reasons.append("")
        else:
            reasons.append(f"METRIC:{metric_id}:{row.status}:{row.reason}")
    return values, direction, tuple(reasons)


def _support_record(
    dataset_id: str,
    masks: Sequence[np.ndarray],
    reason_columns: Sequence[tuple[str, ...]],
) -> tuple[SupportRecord, np.ndarray]:
    complete = np.logical_and.reduce(tuple(np.isfinite(mask) for mask in masks))
    model_ids = _model_ids()
    reasons: list[tuple[str, tuple[str, ...]]] = []
    for index, model_id in enumerate(model_ids):
        row_reasons = tuple(
            column[index] for column in reason_columns if column[index]
        )
        if not complete[index] and not row_reasons:
            row_reasons = ("REFERENCE:UNAVAILABLE",)
        if row_reasons:
            reasons.append((model_id, row_reasons))
    configuration_counts = tuple(
        (
            configuration,
            int(np.count_nonzero(complete[offset:offset + len(SEEDS)])),
        )
        for configuration_index, configuration in enumerate(CANDIDATE_IDS)
        for offset in (configuration_index * len(SEEDS),)
    )
    return (
        SupportRecord(
            dataset_id,
            model_ids,
            tuple(bool(value) for value in complete),
            int(np.count_nonzero(complete)),
            configuration_counts,
            tuple(reasons),
        ),
        complete,
    )


def _joint_static_support(
    *,
    dataset_ids: tuple[str, ...],
    metric_ids: Sequence[str],
    reference_specs: Sequence[tuple[str, str]],
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    chain_statistics: Mapping[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
) -> dict[str, tuple[SupportRecord, np.ndarray]]:
    result: dict[str, tuple[SupportRecord, np.ndarray]] = {}
    for dataset_id in dataset_ids:
        arrays: list[np.ndarray] = []
        reasons: list[tuple[str, ...]] = []
        for metric_id in dict.fromkeys(metric_ids):
            metric, _, metric_reasons = _oriented_values(
                models[dataset_id], metric_id
            )
            arrays.append(metric)
            reasons.append(metric_reasons)
        for extractor, aggregate_kind in dict.fromkeys(reference_specs):
            reference = chains[extractor][dataset_id]
            arrays.append(
                chain_statistics[(extractor, dataset_id, aggregate_kind)][0]
            )
            reasons.append(_chain_reason_columns(reference, extractor))
        result[dataset_id] = _support_record(dataset_id, arrays, reasons)
    return result


def _observed_rho(first: np.ndarray, second: np.ndarray) -> tuple[float | None, str | None]:
    if np.all(first == first[0]):
        return None, "CONSTANT_METRIC_VECTOR"
    if np.all(second == second[0]):
        return None, "CONSTANT_REFERENCE_VECTOR"
    first_ranks = rankdata(first, method="average")
    second_ranks = rankdata(second, method="average")
    if np.array_equal(first_ranks, second_ranks):
        return 1.0, None
    if np.array_equal(first_ranks + second_ranks, np.full(len(first), len(first) + 1.0)):
        return -1.0, None
    value = float(spearmanr(first_ranks, second_ranks).statistic)
    if not math.isfinite(value):
        raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: observed secondary rho")
    return value, None


def _replica_rho(
    first: np.ndarray,
    second: np.ndarray,
    cache: dict[tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    cache_key: tuple[int, bytes] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if first.ndim == 1:
        first_ranks = rankdata(first, method="average")
        centered_first = first_ranks - first_ranks.mean()
        first_norm = float(np.linalg.norm(centered_first))
        constant_first = np.full(second.shape[0], first_norm == 0.0)
        centered_first_rows = np.broadcast_to(centered_first, second.shape)
        first_norms = np.full(second.shape[0], first_norm)
    else:
        first_ranks = rankdata(first, axis=1, method="average")
        centered_first_rows = first_ranks - first_ranks.mean(axis=1, keepdims=True)
        first_norms = np.linalg.norm(centered_first_rows, axis=1)
        constant_first = first_norms == 0.0
    cached = None if cache is None or cache_key is None else cache.get(cache_key)
    if cached is None:
        second_ranks = rankdata(second, axis=1, method="average")
        centered_second = second_ranks - second_ranks.mean(axis=1, keepdims=True)
        second_norms = np.linalg.norm(centered_second, axis=1)
        constant_second = second_norms == 0.0
        if cache is not None and cache_key is not None:
            cache[cache_key] = centered_second, second_norms, constant_second
    else:
        centered_second, second_norms, constant_second = cached
    safe_first = np.where(first_norms == 0.0, 1.0, first_norms)
    safe_second = np.where(second_norms == 0.0, 1.0, second_norms)
    values = np.sum(centered_first_rows * centered_second, axis=1) / (
        safe_first * safe_second
    )
    comparison_second_ranks = centered_second + (second.shape[1] + 1.0) / 2.0
    same = np.all(first_ranks == comparison_second_ranks, axis=1)
    reverse = np.all(
        first_ranks + comparison_second_ranks == first.shape[-1] + 1.0, axis=1
    )
    values[same] = 1.0
    values[reverse] = -1.0
    return values, constant_first, constant_second


@dataclass(frozen=True, slots=True)
class _PendingSecondaryAnalysis:
    analysis: SecondaryAnalysis
    valid_attempts: np.ndarray | None
    contexts: tuple[
        tuple[tuple[str, str, str, str, tuple[str, ...]], np.ndarray], ...
    ]
    estimate_replicas: np.ndarray | None
    matched_replicas: np.ndarray | None
    difference_replicas: np.ndarray | None
    component_ids: tuple[str, ...]


def _secondary_from_arrays(
    *,
    analysis_id: str,
    family: str,
    metric_id: str,
    matched_metric_id: str | None,
    reference_id: str,
    matched_reference_id: str | None,
    direction: str,
    dataset_ids: tuple[str, ...],
    candidate_observed: Mapping[str, np.ndarray],
    candidate_replicas: Mapping[str, np.ndarray | None],
    reference_observed: Mapping[str, np.ndarray],
    reference_replicas: Mapping[str, np.ndarray],
    reference_zero_support: Mapping[str, np.ndarray],
    candidate_zero_normalizer: Mapping[str, np.ndarray] | None,
    matched_observed: Mapping[str, np.ndarray] | None,
    matched_replicas: Mapping[str, np.ndarray | None] | None,
    matched_reference_observed: Mapping[str, np.ndarray] | None,
    matched_reference_replicas: Mapping[str, np.ndarray] | None,
    matched_reference_zero_support: Mapping[str, np.ndarray] | None,
    reason_columns: Mapping[str, tuple[tuple[str, ...], ...]],
    aggregate: bool,
    rho_cache: dict[
        tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    support_override: Mapping[str, tuple[SupportRecord, np.ndarray]] | None = None,
) -> _PendingSecondaryAnalysis:
    support_rows: list[SupportRecord] = []
    masks: dict[str, np.ndarray] = {}
    for dataset_id in dataset_ids:
        arrays = [candidate_observed[dataset_id], reference_observed[dataset_id]]
        if matched_observed is not None and matched_reference_observed is not None:
            arrays.extend((matched_observed[dataset_id], matched_reference_observed[dataset_id]))
        support, mask = (
            _support_record(dataset_id, arrays, reason_columns[dataset_id])
            if support_override is None
            else support_override[dataset_id]
        )
        support_rows.append(support)
        masks[dataset_id] = mask
    if any(
        row.complete_count < MIN_DATASET_MODELS
        or any(count < MIN_CONFIGURATION_SEEDS for _, count in row.configuration_counts)
        for row in support_rows
    ):
        return _PendingSecondaryAnalysis(
            SecondaryAnalysis(
                analysis_id, family, SUPPORT_ONLY_REVIEW,
                "MATCHED_SUPPORT_BELOW_THRESHOLD", metric_id, matched_metric_id,
                reference_id, matched_reference_id, direction, tuple(support_rows),
                None, None, None, None, None,
            ),
            None, (), None, None, None, (),
        )

    estimate_components: list[CorrelationComponent] = []
    matched_components: list[CorrelationComponent] = []
    difference_components: list[CorrelationComponent] = []
    for dataset_id in dataset_ids:
        selected = masks[dataset_id]
        value, reason = _observed_rho(
            candidate_observed[dataset_id][selected], reference_observed[dataset_id][selected]
        )
        estimate_components.append(CorrelationComponent(
            dataset_id, AVAILABLE if reason is None else UNAVAILABLE, reason, value
        ))
        if matched_observed is not None and matched_reference_observed is not None:
            matched_value, matched_reason = _observed_rho(
                matched_observed[dataset_id][selected],
                matched_reference_observed[dataset_id][selected],
            )
            matched_components.append(CorrelationComponent(
                dataset_id,
                AVAILABLE if matched_reason is None else UNAVAILABLE,
                matched_reason,
                matched_value,
            ))
            difference_components.append(CorrelationComponent(
                dataset_id,
                AVAILABLE if reason is None and matched_reason is None else UNAVAILABLE,
                reason or matched_reason,
                None if value is None or matched_value is None else value - matched_value,
            ))
    all_component_rows = (estimate_components, matched_components, difference_components)
    if any(row.rho is None for rows in all_component_rows for row in rows):
        return _PendingSecondaryAnalysis(
            SecondaryAnalysis(
                analysis_id, family, OBSERVED_COMPONENT_UNAVAILABLE,
                "OBSERVED_COMPONENT_UNAVAILABLE", metric_id, matched_metric_id,
                reference_id, matched_reference_id, direction, tuple(support_rows),
                SecondaryEstimate(tuple(estimate_components), None),
                SecondaryEstimate(tuple(matched_components), None)
                if matched_components else None,
                SecondaryEstimate(tuple(difference_components), None)
                if difference_components else None,
                None, None,
            ),
            None, (), None, None, None, (),
        )

    def summarized(rows: list[CorrelationComponent]) -> SecondaryEstimate | None:
        if not rows:
            return None
        values = tuple(float(row.rho) for row in rows)
        return SecondaryEstimate(
            tuple(rows), math.fsum(values) / len(dataset_ids) if aggregate else None
        )

    estimate = summarized(estimate_components)
    matched = summarized(matched_components)
    difference = summarized(difference_components)
    direction_disagreement = (
        None
        if matched is None
        or estimate is None
        or matched.aggregate is None
        or estimate.aggregate is None
        else (estimate.aggregate > 0.0) != (matched.aggregate > 0.0)
    )

    joint_valid = np.ones(BOOTSTRAP_MAX_ATTEMPTS, dtype=bool)
    component_replicas: list[np.ndarray] = []
    matched_component_replicas: list[np.ndarray] = []
    context_masks: list[tuple[tuple[str, str, str, str, tuple[str, ...]], np.ndarray]] = []
    model_ids = _model_ids()
    for dataset_id in dataset_ids:
        selected = masks[dataset_id]
        candidate = candidate_replicas[dataset_id]
        candidate_values = (
            candidate[:, selected] if candidate is not None else candidate_observed[dataset_id][selected]
        )
        reference_values = reference_replicas[dataset_id][:, selected]
        finite = np.all(np.isfinite(reference_values), axis=1)
        if candidate is not None:
            finite &= np.all(np.isfinite(candidate_values), axis=1)
        rho, constant_metric, constant_reference = _replica_rho(
            np.nan_to_num(candidate_values), np.nan_to_num(reference_values),
            rho_cache, (id(reference_replicas[dataset_id]), selected.tobytes())
        )
        component_replicas.append(rho)
        context_masks.append(((
            "CONSTANT_METRIC_VECTOR", dataset_id, "metric", metric_id,
            tuple(model_id for model_id, keep in zip(model_ids, selected, strict=True) if keep),
        ), finite & constant_metric))
        context_masks.append(((
            "CONSTANT_REFERENCE_VECTOR", dataset_id, "reference", reference_id,
            tuple(model_id for model_id, keep in zip(model_ids, selected, strict=True) if keep),
        ), finite & constant_reference))
        for model_index, model_id in enumerate(model_ids):
            if selected[model_index]:
                context_masks.append(((
                    "NO_RESAMPLED_REFERENCE_SUPPORT", dataset_id, "reference",
                    reference_id, (model_id,),
                ), reference_zero_support[dataset_id][:, model_index]))
                if candidate_zero_normalizer is not None:
                    context_masks.append(((
                        ZERO_RESAMPLED_METRIC_NORMALIZER, dataset_id, "metric",
                        metric_id, (model_id,),
                    ), candidate_zero_normalizer[dataset_id][:, model_index]))
        block_valid = finite & ~constant_metric & ~constant_reference
        if matched_observed is not None and matched_reference_observed is not None:
            matched_candidate = matched_replicas[dataset_id]  # type: ignore[index]
            matched_candidate_values = (
                matched_candidate[:, selected]
                if matched_candidate is not None
                else matched_observed[dataset_id][selected]
            )
            matched_reference_values = matched_reference_replicas[dataset_id][:, selected]  # type: ignore[index]
            matched_finite = np.all(np.isfinite(matched_reference_values), axis=1)
            if matched_candidate is not None:
                matched_finite &= np.all(np.isfinite(matched_candidate_values), axis=1)
            matched_rho, matched_constant_metric, matched_constant_reference = _replica_rho(
                np.nan_to_num(matched_candidate_values),
                np.nan_to_num(matched_reference_values),
                rho_cache,
                (id(matched_reference_replicas[dataset_id]), selected.tobytes()),
            )
            matched_component_replicas.append(matched_rho)
            context_masks.append(((
                "CONSTANT_METRIC_VECTOR", dataset_id, "matched_metric",
                matched_metric_id or metric_id,
                tuple(model_id for model_id, keep in zip(model_ids, selected, strict=True) if keep),
            ), matched_finite & matched_constant_metric))
            context_masks.append(((
                "CONSTANT_REFERENCE_VECTOR", dataset_id, "matched_reference",
                matched_reference_id or reference_id,
                tuple(model_id for model_id, keep in zip(model_ids, selected, strict=True) if keep),
            ), matched_finite & matched_constant_reference))
            for model_index, model_id in enumerate(model_ids):
                if selected[model_index]:
                    context_masks.append(((
                        "NO_RESAMPLED_REFERENCE_SUPPORT", dataset_id,
                        "matched_reference", matched_reference_id or reference_id,
                        (model_id,),
                    ), matched_reference_zero_support[dataset_id][:, model_index]))  # type: ignore[index]
            block_valid &= (
                matched_finite & ~matched_constant_metric & ~matched_constant_reference
            )
        joint_valid &= block_valid

    estimate_matrix = np.column_stack(component_replicas)
    if aggregate:
        estimate_matrix = np.column_stack((estimate_matrix, estimate_matrix.mean(axis=1)))
    matched_matrix: np.ndarray | None = None
    difference_matrix: np.ndarray | None = None
    if matched_component_replicas:
        matched_matrix = np.column_stack(matched_component_replicas)
        if aggregate:
            matched_matrix = np.column_stack((matched_matrix, matched_matrix.mean(axis=1)))
        difference_matrix = estimate_matrix - matched_matrix
    component_ids = (*dataset_ids, "aggregate") if aggregate else dataset_ids
    return _PendingSecondaryAnalysis(
        SecondaryAnalysis(
            analysis_id, family, VALID, None, metric_id, matched_metric_id,
            reference_id, matched_reference_id, direction, tuple(support_rows),
            estimate, matched, difference, direction_disagreement, None,
        ),
        joint_valid,
        tuple(context_masks),
        estimate_matrix,
        matched_matrix,
        difference_matrix,
        component_ids,
    )


def _finalize_secondary_block(
    rows: Sequence[_PendingSecondaryAnalysis], block_id: str
) -> tuple[SecondaryAnalysis, ...]:
    active = tuple(row for row in rows if row.valid_attempts is not None)
    if not active:
        return tuple(row.analysis for row in rows)
    joint_valid = np.logical_and.reduce(
        tuple(row.valid_attempts for row in active)  # type: ignore[arg-type]
    )
    selected_attempts = np.flatnonzero(joint_valid)[:BOOTSTRAP_REPLICAS]
    accepted = len(selected_attempts)
    attempts_used = (
        int(selected_attempts[-1]) + 1
        if accepted == BOOTSTRAP_REPLICAS
        else BOOTSTRAP_MAX_ATTEMPTS
    )
    combined_contexts: dict[
        tuple[str, str, str, str, tuple[str, ...]], np.ndarray
    ] = {}
    for row in active:
        for context, mask in row.contexts:
            existing = combined_contexts.get(context)
            combined_contexts[context] = mask.copy() if existing is None else existing | mask
    invalid_attempts: list[InvalidBootstrapAttempt] = []
    ordered_contexts = tuple(sorted(combined_contexts.items()))
    for attempt_index in np.flatnonzero(~joint_valid[:attempts_used]):
        reasons = tuple(
            InvalidBootstrapReason(
                reason, dataset_id, block_id, variant_kind, variant_id, affected
            )
            for (reason, dataset_id, variant_kind, variant_id, affected), mask
            in ordered_contexts
            if bool(mask[int(attempt_index)])
        )
        if not reasons:
            raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: invalid attempt lacks reasons")
        invalid_attempts.append(InvalidBootstrapAttempt(int(attempt_index), reasons))
    invalid_count = attempts_used - accepted
    if invalid_count != len(invalid_attempts):
        raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: invalid attempt accounting")

    def intervals(
        matrix: np.ndarray | None, component_ids: tuple[str, ...]
    ) -> tuple[Interval, ...]:
        if matrix is None or accepted < BOOTSTRAP_REPLICAS:
            return ()
        bounds = np.percentile(
            matrix[selected_attempts], PERCENTILES, axis=0, method="linear"
        )
        if not np.all(np.isfinite(bounds)):
            raise ValueError("BOOTSTRAP_INVARIANT_VIOLATION: secondary percentile")
        return tuple(
            Interval(component_id, float(bounds[0, index]), float(bounds[1, index]))
            for index, component_id in enumerate(component_ids)
        )

    finalized: list[SecondaryAnalysis] = []
    for row in rows:
        if row.valid_attempts is None:
            finalized.append(row.analysis)
            continue
        bootstrap = SecondaryBootstrap(
            VALID if accepted == BOOTSTRAP_REPLICAS else UNSTABLE_BOOTSTRAP,
            accepted,
            attempts_used,
            invalid_count,
            invalid_count / attempts_used,
            tuple(invalid_attempts),
            intervals(row.estimate_replicas, row.component_ids),
            intervals(row.matched_replicas, row.component_ids),
            intervals(row.difference_replicas, row.component_ids),
        )
        finalized.append(replace(row.analysis, bootstrap=bootstrap))
    return tuple(finalized)


def _chain_reason_columns(
    values: tuple[ChainScoreResult, ...], extractor: str
) -> tuple[str, ...]:
    return tuple(
        "" if row.status == CHAIN_VALID else f"CHAIN:{extractor}:{row.status}:{row.reason}"
        for row in values
    )


def _static_metric_analysis(
    *,
    analysis_id: str,
    family: str,
    metric_id: str,
    matched_metric_id: str | None,
    dataset_ids: tuple[str, ...],
    reference_extractor: str,
    matched_reference_extractor: str | None,
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    chain_statistics: Mapping[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    rho_cache: dict[
        tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    aggregate: bool = True,
    support_override: Mapping[str, tuple[SupportRecord, np.ndarray]] | None = None,
) -> _PendingSecondaryAnalysis:
    candidate_observed: dict[str, np.ndarray] = {}
    reference_observed: dict[str, np.ndarray] = {}
    reference_replicas: dict[str, np.ndarray] = {}
    reference_zero: dict[str, np.ndarray] = {}
    matched_observed: dict[str, np.ndarray] | None = {} if matched_metric_id else None
    matched_reference_observed: dict[str, np.ndarray] | None = (
        {} if matched_metric_id else None
    )
    matched_reference_replicas: dict[str, np.ndarray] | None = (
        {} if matched_metric_id else None
    )
    matched_reference_zero: dict[str, np.ndarray] | None = (
        {} if matched_metric_id else None
    )
    reason_columns: dict[str, tuple[tuple[str, ...], ...]] = {}
    direction: str | None = None
    for dataset_id in dataset_ids:
        metric, observed_direction, metric_reasons = _oriented_values(
            models[dataset_id], metric_id
        )
        if direction is None:
            direction = observed_direction
        elif direction != observed_direction:
            raise ValueError("metric direction differs across datasets")
        candidate_observed[dataset_id] = metric
        reference = chains[reference_extractor][dataset_id]
        observed, replicas, zero = chain_statistics[
            (reference_extractor, dataset_id, "chain_micro")
        ]
        reference_observed[dataset_id] = observed
        reference_replicas[dataset_id] = replicas
        reference_zero[dataset_id] = zero
        columns: list[tuple[str, ...]] = [
            metric_reasons, _chain_reason_columns(reference, reference_extractor)
        ]
        if matched_metric_id is not None:
            matched_metric, matched_direction, matched_reasons = _oriented_values(
                models[dataset_id], matched_metric_id
            )
            if matched_direction != direction:
                raise ValueError("matched metric direction differs")
            matched_observed[dataset_id] = matched_metric  # type: ignore[index]
            matched_extractor = matched_reference_extractor or reference_extractor
            matched_reference = chains[matched_extractor][dataset_id]
            matched_chain, matched_replica, matched_zero = chain_statistics[
                (matched_extractor, dataset_id, "chain_micro")
            ]
            matched_reference_observed[dataset_id] = matched_chain  # type: ignore[index]
            matched_reference_replicas[dataset_id] = matched_replica  # type: ignore[index]
            matched_reference_zero[dataset_id] = matched_zero  # type: ignore[index]
            columns.extend((
                matched_reasons,
                _chain_reason_columns(matched_reference, matched_extractor),
            ))
        reason_columns[dataset_id] = tuple(columns)
    result = _secondary_from_arrays(
        analysis_id=analysis_id,
        family=family,
        metric_id=metric_id,
        matched_metric_id=matched_metric_id,
        reference_id=f"{reference_extractor}:chain_micro",
        matched_reference_id=(
            None
            if matched_metric_id is None
            else f"{matched_reference_extractor or reference_extractor}:chain_micro"
        ),
        direction=direction or "maximize",
        dataset_ids=dataset_ids,
        candidate_observed=candidate_observed,
        candidate_replicas={dataset_id: None for dataset_id in dataset_ids},
        reference_observed=reference_observed,
        reference_replicas=reference_replicas,
        reference_zero_support=reference_zero,
        candidate_zero_normalizer=None,
        matched_observed=matched_observed,
        matched_replicas=(
            None
            if matched_metric_id is None
            else {dataset_id: None for dataset_id in dataset_ids}
        ),
        matched_reference_observed=matched_reference_observed,
        matched_reference_replicas=matched_reference_replicas,
        matched_reference_zero_support=matched_reference_zero,
        reason_columns=reason_columns,
        aggregate=aggregate,
        rho_cache=rho_cache,
        support_override=support_override,
    )
    if any(
        all(
            row.status == METHOD_UNAVAILABLE
            for row in chains[reference_extractor][dataset_id]
        )
        for dataset_id in dataset_ids
    ):
        return _PendingSecondaryAnalysis(
            replace(
                result.analysis,
                status=UNAVAILABLE,
                reason="SELECTED_REFERENCE_METHOD_UNAVAILABLE",
                estimate=None,
                matched_primary=None,
                paired_difference=None,
                direction_disagreement=None,
            ),
            None, (), None, None, None, (),
        )
    return result


def _chain_axis_analysis(
    metric_id: str,
    axis_id: str,
    alternative_extractor: str,
    alternative_aggregate: str,
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    chain_statistics: Mapping[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    rho_cache: dict[
        tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    primary_extractor: str,
    support_override: Mapping[str, tuple[SupportRecord, np.ndarray]] | None = None,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> _PendingSecondaryAnalysis:
    candidate_observed: dict[str, np.ndarray] = {}
    reference_observed: dict[str, np.ndarray] = {}
    reference_replicas: dict[str, np.ndarray] = {}
    reference_zero: dict[str, np.ndarray] = {}
    primary_observed: dict[str, np.ndarray] = {}
    primary_replicas: dict[str, np.ndarray] = {}
    primary_zero: dict[str, np.ndarray] = {}
    reason_columns: dict[str, tuple[tuple[str, ...], ...]] = {}
    direction: str | None = None
    for dataset_id in analysis_context.primary_dataset_ids:
        metric, metric_direction, metric_reasons = _oriented_values(
            models[dataset_id], metric_id
        )
        direction = metric_direction if direction is None else direction
        candidate_observed[dataset_id] = metric
        alternative = chains[alternative_extractor][dataset_id]
        alt_observed, alt_replicas, alt_zero = chain_statistics[
            (alternative_extractor, dataset_id, alternative_aggregate)
        ]
        reference_observed[dataset_id] = alt_observed
        reference_replicas[dataset_id] = alt_replicas
        reference_zero[dataset_id] = alt_zero
        primary = chains[primary_extractor][dataset_id]
        pri_observed, pri_replicas, pri_zero = chain_statistics[
            (primary_extractor, dataset_id, "chain_micro")
        ]
        primary_observed[dataset_id] = pri_observed
        primary_replicas[dataset_id] = pri_replicas
        primary_zero[dataset_id] = pri_zero
        reason_columns[dataset_id] = (
            metric_reasons,
            _chain_reason_columns(alternative, alternative_extractor),
            _chain_reason_columns(primary, primary_extractor),
        )
    return _secondary_from_arrays(
        analysis_id=f"chain_reference:{axis_id}:{metric_id}",
        family="chain_reference_sensitivity",
        metric_id=metric_id,
        matched_metric_id=metric_id,
        reference_id=f"{alternative_extractor}:{alternative_aggregate}",
        matched_reference_id=f"{primary_extractor}:chain_micro",
        direction=direction or "maximize",
        dataset_ids=analysis_context.primary_dataset_ids,
        candidate_observed=candidate_observed,
        candidate_replicas={dataset_id: None for dataset_id in analysis_context.primary_dataset_ids},
        reference_observed=reference_observed,
        reference_replicas=reference_replicas,
        reference_zero_support=reference_zero,
        candidate_zero_normalizer=None,
        matched_observed=candidate_observed,
        matched_replicas={dataset_id: None for dataset_id in analysis_context.primary_dataset_ids},
        matched_reference_observed=primary_observed,
        matched_reference_replicas=primary_replicas,
        matched_reference_zero_support=primary_zero,
        reason_columns=reason_columns,
        aggregate=True,
        rho_cache=rho_cache,
        support_override=support_override,
    )


def _chain_reference_analyses(
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    chain_statistics: Mapping[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    rho_cache: dict[
        tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    primary_extractor: str,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> tuple[SecondaryAnalysis, ...]:
    rows: list[SecondaryAnalysis] = []
    axes = (
        ("document_macro", primary_extractor, "document_macro"),
        ("per_label_reference", "per-label", "chain_micro"),
        ("tfidf_reference", "global" if analysis_context in (D200_ANALYSIS_CONTEXT, D214_ANALYSIS_CONTEXT, D250_ANALYSIS_CONTEXT) else "tfidf", "chain_micro"),
    )
    for axis_id, extractor, aggregate_kind in axes:
        missing = tuple(dataset_id for dataset_id in analysis_context.primary_dataset_ids
                        if dataset_id not in chains.get(extractor, {}))
        if missing:
            for metric_id in CONFIRMATORY_METRIC_IDS:
                direction = _observation(models[analysis_context.primary_dataset_ids[0]][0], metric_id).direction
                rows.append(SecondaryAnalysis(
                    f"chain_reference:{axis_id}:{metric_id}",
                    "chain_reference_sensitivity", NOT_RUN,
                    "REFERENCE_SOURCE_UNAVAILABLE:" + ",".join(missing),
                    metric_id, metric_id, f"{extractor}:{aggregate_kind}",
                    f"{primary_extractor}:chain_micro", direction,
                    (), None, None, None, None, None,
                ))
            continue
        if axis_id == "tfidf_reference" and primary_extractor == "tfidf" and analysis_context == HISTORICAL_ANALYSIS_CONTEXT:
            for metric_id in CONFIRMATORY_METRIC_IDS:
                direction = _observation(models[analysis_context.primary_dataset_ids[0]][0], metric_id).direction
                rows.append(SecondaryAnalysis(
                    f"chain_reference:{axis_id}:{metric_id}",
                    "chain_reference_sensitivity",
                    NOT_APPLICABLE,
                    "TFIDF_IS_SELECTED_PRIMARY",
                    metric_id,
                    metric_id,
                    "tfidf:chain_micro",
                    "tfidf:chain_micro",
                    direction,
                    (), None, None, None, None, None,
                ))
            continue
        support = _joint_static_support(
            dataset_ids=analysis_context.primary_dataset_ids,
            metric_ids=CONFIRMATORY_METRIC_IDS,
            reference_specs=(
                (extractor, aggregate_kind),
                (primary_extractor, "chain_micro"),
            ),
            models=models,
            chains=chains,
            chain_statistics=chain_statistics,
        )
        pending = tuple(
            _chain_axis_analysis(
                metric_id, axis_id, extractor, aggregate_kind, models, chains,
                chain_statistics, rho_cache, primary_extractor, support,
                analysis_context=analysis_context,
            )
            for metric_id in CONFIRMATORY_METRIC_IDS
        )
        rows.extend(_finalize_secondary_block(pending, f"chain_reference:{axis_id}"))
    return tuple(rows)


def _perplexity_analysis(
    perplexities: Mapping[str, tuple[ValidationPerplexityResult, ...]],
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    perplexity_statistics: Mapping[
        str, tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    chain_statistics: Mapping[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    rho_cache: dict[
        tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    primary_extractor: str,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> _PendingSecondaryAnalysis:
    observed_values: dict[str, np.ndarray] = {}
    replica_values: dict[str, np.ndarray] = {}
    zero_normalizers: dict[str, np.ndarray] = {}
    reference_observed: dict[str, np.ndarray] = {}
    reference_replicas: dict[str, np.ndarray] = {}
    reference_zero: dict[str, np.ndarray] = {}
    reason_columns: dict[str, tuple[tuple[str, ...], ...]] = {}
    for dataset_id in analysis_context.primary_dataset_ids:
        dataset_values, dataset_replicas, dataset_zero = perplexity_statistics[
            dataset_id
        ]
        metric_reasons = tuple(
            ""
            if value.status == QUALITY_VALID
            else f"METRIC:validation_perplexity:{value.status}:{value.reason}"
            for value in perplexities[dataset_id]
        )
        observed_values[dataset_id] = dataset_values
        replica_values[dataset_id] = dataset_replicas
        zero_normalizers[dataset_id] = dataset_zero
        primary = chains[primary_extractor][dataset_id]
        observed, replicas, zero = chain_statistics[
            (primary_extractor, dataset_id, "chain_micro")
        ]
        reference_observed[dataset_id] = observed
        reference_replicas[dataset_id] = replicas
        reference_zero[dataset_id] = zero
        reason_columns[dataset_id] = (
            metric_reasons, _chain_reason_columns(primary, primary_extractor)
        )
    return _secondary_from_arrays(
        analysis_id="benchmark:validation_perplexity",
        family="secondary_benchmark",
        metric_id="validation_perplexity",
        matched_metric_id=None,
        reference_id=f"{primary_extractor}:chain_micro",
        matched_reference_id=None,
        direction="minimize",
        dataset_ids=analysis_context.primary_dataset_ids,
        candidate_observed=observed_values,
        candidate_replicas=replica_values,
        reference_observed=reference_observed,
        reference_replicas=reference_replicas,
        reference_zero_support=reference_zero,
        candidate_zero_normalizer=zero_normalizers,
        matched_observed=None,
        matched_replicas=None,
        matched_reference_observed=None,
        matched_reference_replicas=None,
        matched_reference_zero_support=None,
        reason_columns=reason_columns,
        aggregate=True,
        rho_cache=rho_cache,
    )


def _fisher_analysis(
    metric_id: str,
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    chains: Mapping[str, Mapping[str, tuple[ChainScoreResult, ...]]],
    chain_statistics: Mapping[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    rho_cache: dict[
        tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    primary_extractor: str,
    support_override: Mapping[str, tuple[SupportRecord, np.ndarray]] | None = None,
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> _PendingSecondaryAnalysis:
    base = _static_metric_analysis(
        analysis_id=f"fisher_z:{metric_id}",
        family="fisher_z_sensitivity",
        metric_id=metric_id,
        matched_metric_id=None,
        dataset_ids=analysis_context.primary_dataset_ids,
        reference_extractor=primary_extractor,
        matched_reference_extractor=None,
        models=models,
        chains=chains,
        chain_statistics=chain_statistics,
        rho_cache=rho_cache,
        support_override=support_override,
    )
    if base.analysis.status != VALID or base.analysis.estimate is None:
        return base
    component_values = tuple(
        float(row.rho) for row in base.analysis.estimate.components
    )
    arithmetic = math.fsum(component_values) / len(analysis_context.primary_dataset_ids)
    arithmetic_estimate = SecondaryEstimate(
        base.analysis.estimate.components, arithmetic
    )
    if any(not -1.0 < value < 1.0 for value in component_values):
        return _PendingSecondaryAnalysis(
            SecondaryAnalysis(
                base.analysis.analysis_id,
                base.analysis.family,
                OBSERVED_COMPONENT_UNAVAILABLE,
                FISHER_BOUNDARY_COMPONENT,
                metric_id,
                metric_id,
                f"{primary_extractor}:chain_micro:fisher_z",
                f"{primary_extractor}:chain_micro:arithmetic",
                base.analysis.direction,
                base.analysis.support,
                SecondaryEstimate(base.analysis.estimate.components, None),
                arithmetic_estimate,
                None,
                None,
                None,
            ),
            None, (), None, None, None, (),
        )
    fisher_point = math.tanh(math.fsum(math.atanh(value) for value in component_values) / len(analysis_context.primary_dataset_ids))
    estimate = SecondaryEstimate(base.analysis.estimate.components, fisher_point)
    difference = SecondaryEstimate(
        tuple(
            CorrelationComponent(row.dataset_id, AVAILABLE, None, 0.0)
            for row in base.analysis.estimate.components
        ),
        fisher_point - arithmetic,
    )
    components = base.estimate_replicas[:, :len(analysis_context.primary_dataset_ids)]  # type: ignore[index]
    boundaries = (components == -1.0) | (components == 1.0)
    fisher_valid = base.valid_attempts & ~np.any(boundaries, axis=1)  # type: ignore[operator]
    contexts = list(base.contexts)
    model_ids = _model_ids()
    for dataset_index, dataset_id in enumerate(analysis_context.primary_dataset_ids):
        selected = np.asarray(base.analysis.support[dataset_index].complete_mask, dtype=bool)
        contexts.append(((
            FISHER_BOUNDARY_COMPONENT,
            dataset_id,
            "aggregate",
            metric_id,
            tuple(
                model_id
                for model_id, keep in zip(model_ids, selected, strict=True)
                if keep
            ),
        ), boundaries[:, dataset_index]))
    nonboundary = ~np.any(boundaries, axis=1)
    fisher_replicas = np.full(BOOTSTRAP_MAX_ATTEMPTS, np.nan, dtype=np.float64)
    fisher_replicas[nonboundary] = np.tanh(
        np.mean(np.arctanh(components[nonboundary]), axis=1)
    )
    arithmetic_replicas = np.mean(components, axis=1)
    fisher_matrix = np.column_stack((components, fisher_replicas))
    arithmetic_matrix = np.column_stack((components, arithmetic_replicas))
    return _PendingSecondaryAnalysis(
        SecondaryAnalysis(
            base.analysis.analysis_id,
            base.analysis.family,
            VALID,
            None,
            metric_id,
            metric_id,
            f"{primary_extractor}:chain_micro:fisher_z",
            f"{primary_extractor}:chain_micro:arithmetic",
            base.analysis.direction,
            base.analysis.support,
            estimate,
            arithmetic_estimate,
            difference,
            (fisher_point > 0.0) != (arithmetic > 0.0),
            None,
        ),
        fisher_valid,
        tuple(contexts),
        fisher_matrix,
        arithmetic_matrix,
        fisher_matrix - arithmetic_matrix,
        (*analysis_context.primary_dataset_ids, "aggregate"),
    )


def _min_kl_analysis(
    branch: str,
    models: Mapping[str, tuple[ModelScoreResult, ...]],
    min_kls: Mapping[str, Mapping[str, tuple[MinKLScoreResult, ...]]],
    analysis_context: AnalysisContext = HISTORICAL_ANALYSIS_CONTEXT,
) -> MinKLBranchAnalysis:
    missing = tuple(dataset_id for dataset_id in analysis_context.spawn_dataset_ids
                    if dataset_id not in min_kls.get(branch, {}))
    if missing:
        return MinKLBranchAnalysis(branch, NOT_RUN,
                                   "MIN_KL_SOURCE_UNAVAILABLE:" + ",".join(missing),
                                   (), (), ())
    support_rows: list[SupportRecord] = []
    selected: dict[str, np.ndarray] = {}
    for dataset_id in analysis_context.spawn_dataset_ids:
        references = np.asarray([
            np.nan if row.model_mean_negative_min_kl is None
            else row.model_mean_negative_min_kl
            for row in min_kls[branch][dataset_id]
        ])
        metric_arrays = [
            _oriented_values(models[dataset_id], metric_id)[0]
            for metric_id in CONFIRMATORY_METRIC_IDS
        ]
        min_reasons = tuple(
            "" if row.status == MIN_KL_VALID
            else f"MIN_KL:{branch}:{row.status}:{row.reason}"
            for row in min_kls[branch][dataset_id]
        )
        metric_reasons = tuple(
            "" if all(math.isfinite(values[index]) for values in metric_arrays)
            else "CONFIRMATORY_METRIC_UNAVAILABLE"
            for index in range(len(_model_ids()))
        )
        support, mask = _support_record(
            dataset_id, (references, *metric_arrays), (min_reasons, metric_reasons)
        )
        support_rows.append(support)
        selected[dataset_id] = mask
    if any(
        row.complete_count < MIN_DATASET_MODELS
        or any(count < MIN_CONFIGURATION_SEEDS for _, count in row.configuration_counts)
        for row in support_rows if row.dataset_id in analysis_context.primary_dataset_ids
    ):
        return MinKLBranchAnalysis(
            branch, SUPPORT_ONLY_REVIEW, "MATCHED_SUPPORT_BELOW_THRESHOLD",
            tuple(support_rows), (), (),
        )
    estimates: list[MetricEstimate] = []
    for metric_id in CONFIRMATORY_METRIC_IDS:
        direction: str | None = None
        components: list[CorrelationComponent] = []
        for dataset_index, dataset_id in enumerate(analysis_context.spawn_dataset_ids):
            support = support_rows[dataset_index]
            if (
                support.complete_count < MIN_DATASET_MODELS
                or any(
                    count < MIN_CONFIGURATION_SEEDS
                    for _, count in support.configuration_counts
                )
            ):
                components.append(CorrelationComponent(
                    dataset_id,
                    UNAVAILABLE,
                    "MATCHED_SUPPORT_BELOW_THRESHOLD",
                    None,
                ))
                continue
            metric, observed_direction, _ = _oriented_values(models[dataset_id], metric_id)
            direction = observed_direction if direction is None else direction
            reference = np.asarray([
                row.model_mean_negative_min_kl
                for row in min_kls[branch][dataset_id]
            ], dtype=np.float64)
            mask = selected[dataset_id]
            value, reason = _observed_rho(metric[mask], reference[mask])
            components.append(CorrelationComponent(
                dataset_id, AVAILABLE if reason is None else UNAVAILABLE, reason, value
            ))
        core_components = [
            row for row in components if row.dataset_id in analysis_context.primary_dataset_ids
        ]
        if any(row.rho is None for row in core_components):
            estimates.append(MetricEstimate(
                metric_id, direction or "maximize", tuple(components),
                None, None, None, None, None, None,
            ))
            continue
        core = tuple(float(row.rho) for row in core_components)
        estimates.append(MetricEstimate(
            metric_id,
            direction or "maximize",
            tuple(components),
            math.fsum(core) / len(analysis_context.primary_dataset_ids),
            min(core),
            max(core),
            max(core) - min(core),
            sum(value > 0.0 for value in core),
            "NO_SIGN_DISAGREEMENT" if all(value > 0.0 for value in core)
            else "SIGN_DISAGREEMENT",
        ))
    if any(row.bar_rho is None for row in estimates):
        return MinKLBranchAnalysis(
            branch, OBSERVED_COMPONENT_UNAVAILABLE, "OBSERVED_COMPONENT_UNAVAILABLE",
            tuple(support_rows), tuple(estimates), (),
        )
    ranking = tuple(
        row.metric_id
        for row in sorted(estimates, key=lambda row: (-row.bar_rho, row.metric_id))  # type: ignore[operator]
    )
    return MinKLBranchAnalysis(
        branch, VALID, None, tuple(support_rows), tuple(estimates), ranking
    )


@dataclass(frozen=True, slots=True)
class LabelITARReferenceSourceBinding:
    """Trusted model and reference score hashes for a D255 candidate slot."""

    dataset_id: str
    configuration: str
    seed: int
    model_score_sha256: str
    global_chain_score_sha256: str
    per_label_chain_score_sha256: str
    tfidf_chain_score_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "configuration": self.configuration,
            "seed": self.seed,
            "model_score_sha256": self.model_score_sha256,
            "global_chain_score_sha256": self.global_chain_score_sha256,
            "per_label_chain_score_sha256": self.per_label_chain_score_sha256,
            "tfidf_chain_score_sha256": self.tfidf_chain_score_sha256,
        }


@dataclass(frozen=True, slots=True)
class LabelITARReferenceStatisticsResult:
    """Five-corpus paired LabelITAR comparisons, with separate availability."""

    status: str
    source_bindings: tuple[LabelITARReferenceSourceBinding, ...]
    document_bindings: tuple[DocumentBinding, ...]
    random_stream: SecondaryRandomStream
    chain_reference_sensitivities: tuple[SecondaryAnalysis, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": D255_ANALYSIS_CONTEXT.secondary_schema,
            "status": self.status,
            "available_dataset_ids": list(D255_ANALYSIS_CONTEXT.primary_dataset_ids),
            "availability": [
                {"dataset_id": dataset_id,
                 "status": AVAILABLE if dataset_id in D255_ANALYSIS_CONTEXT.primary_dataset_ids else METHOD_UNAVAILABLE}
                for dataset_id in D250_ANALYSIS_CONTEXT.primary_dataset_ids
            ],
            "full_seven_corpus_statistics_status": NOT_RUN,
            "source_bindings": [row.to_dict() for row in self.source_bindings],
            "document_bindings": [row.to_dict() for row in self.document_bindings],
            "random_stream": self.random_stream.to_dict(),
            "chain_reference_sensitivities": [row.to_dict() for row in self.chain_reference_sensitivities],
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


def analyze_label_itar_reference_statistics(
    *,
    model_scores: Mapping[str, Mapping[str, Mapping[int, ModelScoreResult]]],
    chain_scores: Mapping[str, Mapping[str, Mapping[str, Mapping[int, ChainScoreResult]]]],
    validation_document_ids: Mapping[str, Sequence[str]],
    trusted_source_bindings: Sequence[LabelITARReferenceSourceBinding],
) -> LabelITARReferenceStatisticsResult:
    """Analyze only the frozen D255 global/per-label chain-micro comparisons."""

    context = D255_ANALYSIS_CONTEXT
    documents = _secondary_documents(validation_document_ids, context)
    if not isinstance(model_scores, Mapping) or tuple(model_scores) != context.spawn_dataset_ids:
        raise ValueError("D255 model source dataset inventory differs")
    if not isinstance(chain_scores, Mapping) or tuple(chain_scores) != SECONDARY_CHAIN_EXTRACTORS:
        raise ValueError("D255 chain source extractor inventory differs")
    for extractor in SECONDARY_CHAIN_EXTRACTORS:
        if not isinstance(chain_scores[extractor], Mapping) or tuple(chain_scores[extractor]) != context.spawn_dataset_ids:
            raise ValueError("D255 chain source dataset inventory differs")
    if isinstance(trusted_source_bindings, (str, bytes)) or not isinstance(trusted_source_bindings, Sequence):
        raise TypeError("D255 trusted bindings must be an ordered sequence")
    bindings = tuple(trusted_source_bindings)
    if len(bindings) != len(context.spawn_dataset_ids) * len(CANDIDATE_IDS) * len(SEEDS):
        raise ValueError("D255 trusted binding inventory differs")
    models = {}
    chains = {extractor: {} for extractor in SECONDARY_CHAIN_EXTRACTORS}
    binding_index = 0
    for dataset_id in context.spawn_dataset_ids:
        sources = (model_scores[dataset_id], *(chain_scores[e][dataset_id] for e in SECONDARY_CHAIN_EXTRACTORS))
        if any(not isinstance(source, Mapping) or tuple(source) != CANDIDATE_IDS for source in sources):
            raise ValueError("D255 source configuration inventory differs")
        dataset_models = []
        dataset_chains = {extractor: [] for extractor in SECONDARY_CHAIN_EXTRACTORS}
        for configuration in CANDIDATE_IDS:
            if any(
                not isinstance(source[configuration], Mapping)
                or tuple(source[configuration]) != SEEDS
                or any(type(seed) is not int for seed in source[configuration])
                for source in sources
            ):
                raise ValueError("D255 source seed inventory differs")
            for seed in SEEDS:
                binding = bindings[binding_index]
                binding_index += 1
                if type(binding) is not LabelITARReferenceSourceBinding:
                    raise TypeError("D255 source binding type differs")
                if (type(binding.dataset_id) is not str or type(binding.configuration) is not str
                        or type(binding.seed) is not int
                        or (binding.dataset_id, binding.configuration, binding.seed) != (dataset_id, configuration, seed)):
                    raise ValueError("D255 trusted binding slot identity differs")
                model = model_scores[dataset_id][configuration][seed]
                if type(model) is not ModelScoreResult:
                    raise TypeError("D255 model source must be ModelScoreResult")
                validated = validate_model_score_payload(model.to_dict())
                if validated.canonical_bytes != model.canonical_bytes:
                    raise ValueError("D255 model source differs from validated payload")
                chain_values = tuple(chain_scores[e][dataset_id][configuration][seed] for e in SECONDARY_CHAIN_EXTRACTORS)
                for extractor, chain in zip(SECONDARY_CHAIN_EXTRACTORS, chain_values, strict=True):
                    _validate_chain_source(chain, dataset_id, extractor, documents[dataset_id])
                    if chain.status == METHOD_UNAVAILABLE:
                        raise ValueError("D255 available corpus reference method is unavailable")
                if len({tuple(chain.specific_topic_ids) for chain in chain_values}) != 1:
                    raise ValueError("D255 cross-source specific-topic identity differs")
                digests = (binding.model_score_sha256, binding.global_chain_score_sha256,
                           binding.per_label_chain_score_sha256, binding.tfidf_chain_score_sha256)
                for payload, digest in zip((model, *chain_values), digests, strict=True):
                    _sha256_value(digest, "D255 trusted source SHA-256")
                    if sha256(payload.canonical_bytes).hexdigest() != digest:
                        raise ValueError("D255 source differs from trusted binding")
                dataset_models.append(model)
                for extractor, chain in zip(SECONDARY_CHAIN_EXTRACTORS, chain_values, strict=True):
                    dataset_chains[extractor].append(chain)
        models[dataset_id] = tuple(dataset_models)
        for extractor in SECONDARY_CHAIN_EXTRACTORS:
            chains[extractor][dataset_id] = tuple(dataset_chains[extractor])
    _confirmatory_directions(models, context)
    statistics, _, stream = _prepare_secondary_bootstrap_statistics(
        chains, {}, documents, "tfidf", chain_micro_only=True, analysis_context=context,
    )
    rows = []
    rho_cache = {}
    for extractor, axis_id in (("global", "global_reference"), ("per-label", "per_label_reference")):
        support = _joint_static_support(
            dataset_ids=context.primary_dataset_ids, metric_ids=CONFIRMATORY_METRIC_IDS,
            reference_specs=((extractor, "chain_micro"), ("tfidf", "chain_micro")),
            models=models, chains=chains, chain_statistics=statistics,
        )
        pending = tuple(
            _chain_axis_analysis(
                metric_id, axis_id, extractor, "chain_micro", models, chains,
                statistics, rho_cache, "tfidf", support, context,
            )
            for metric_id in CONFIRMATORY_METRIC_IDS
        )
        rows.extend(_finalize_secondary_block(pending, f"chain_reference:{axis_id}"))
    status = VALID if all(row.status == VALID and row.bootstrap is not None and row.bootstrap.status == VALID for row in rows) else SUPPORT_ONLY_REVIEW
    document_bindings = tuple(
        DocumentBinding(dataset_id, len(identifiers), sha256(canonical_json_bytes(list(identifiers))).hexdigest())
        for dataset_id, identifiers in documents.items()
    )
    return LabelITARReferenceStatisticsResult(status, bindings, document_bindings, stream, tuple(rows))


def validate_label_itar_reference_statistics_payload(
    payload: Mapping[str, object], **sources: object,
) -> LabelITARReferenceStatisticsResult:
    """Recompute the narrow D255 scientific result from independently read sources."""

    expected = analyze_label_itar_reference_statistics(**sources)
    if canonical_json_bytes(payload) != expected.canonical_bytes:
        raise ValueError("D255 reference statistics payload differs from recomputed sources")
    return expected


D269_METRIC_IDS = (*CONFIRMATORY_METRIC_IDS, "negative_validation_perplexity")
D269_SUBSET_SIZES = (1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def annotation_sufficiency_weights(counts: np.ndarray, population_size: int) -> np.ndarray:
    """Rao–Wu–Yue weights; rows contain multinomial(n-1, 1/n) counts."""
    counts = np.asarray(counts, dtype=float)
    n = counts.shape[-1]
    if n < 2 or population_size < n or np.any(counts < 0) or not np.all(counts.sum(axis=-1) == n - 1):
        raise ValueError("invalid finite-population bootstrap counts")
    return 1.0 + math.sqrt(1.0 - n / population_size) * (n * counts / (n - 1) - 1.0)


def _sufficiency_json(value):
    """Keep undefined numerical results as JSON null, including replica arrays."""
    if isinstance(value, np.ndarray):
        return _sufficiency_json(value.tolist())
    if isinstance(value, dict):
        return {key: _sufficiency_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sufficiency_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _sufficiency_summary(values: np.ndarray, reference: np.ndarray | None = None) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    valid = np.isfinite(values)
    quantiles = [np.quantile(column[np.isfinite(column)], [0.025, 0.5, 0.975], method="linear").tolist()
                 if np.isfinite(column).any() else [None, None, None] for column in values.T]
    result = {"attempts": len(values), "available_counts": valid.sum(axis=0), "unavailable_counts": (~valid).sum(axis=0),
              "availability_fraction": valid.mean(axis=0) if len(values) else np.full(values.shape[1], np.nan), "quantiles_025_50_975": quantiles,
              "quantiles_conditional_on_availability": (~valid).any(axis=0)}
    if reference is not None:
        errors = np.abs(values - reference)
        result.update({"absolute_error_replicas": errors,
                       "fraction_absolute_error_le_005": (errors <= 0.05).mean(axis=0),
                       "fraction_absolute_error_le_010": (errors <= 0.10).mean(axis=0)})
    # Convert booleans explicitly: numpy scalar booleans are not JSON serializable.
    result["quantiles_conditional_on_availability"] = result["quantiles_conditional_on_availability"].tolist()
    return _sufficiency_json(result)


def _sufficiency_correlations(scores: np.ndarray, metrics: np.ndarray, support_ok: bool, missing_reason: str = "ZERO_INCLUDED_MODEL_CHAIN_COUNT", support_reason: str = "INSUFFICIENT_FIXED_MODEL_SUPPORT") -> tuple[np.ndarray, list]:
    """Use a fixed model mask; loss of any model invalidates that attempt."""
    rho = np.full((len(scores), metrics.shape[1]), np.nan)
    reasons = [[None] * metrics.shape[1] for _ in scores]
    if not support_ok:
        return rho, [[support_reason] * metrics.shape[1] for _ in scores]
    score_valid = np.isfinite(scores).all(axis=1)
    for column in range(metrics.shape[1]):
        values, constant_metric, constant_reference = _replica_rho(metrics[:, column], np.nan_to_num(scores))
        good = score_valid & ~constant_metric & ~constant_reference
        rho[good, column] = values[good]
        for index in np.flatnonzero(~good):
            reasons[index][column] = (missing_reason if not score_valid[index]
                                      else "CONSTANT_METRIC_VECTOR" if constant_metric[index]
                                      else "CONSTANT_REFERENCE_VECTOR")
    return rho, reasons


def _sufficiency_threshold_contrasts(blocks: Sequence[Mapping]) -> list[dict]:
    """Subtract paired attempts, retaining missingness on either threshold."""
    by_threshold = {block["threshold"]: block for block in blocks}
    if 2 not in by_threshold:
        raise ValueError("threshold contrasts require reference threshold 2")
    reference = by_threshold[2]
    contrasts = []
    for threshold in (1, 3, 5, 10):
        if threshold not in by_threshold:
            continue
        block = by_threshold[threshold]
        observed = np.asarray(block["observed_rho"], dtype=float) - np.asarray(reference["observed_rho"], dtype=float)
        replicas = np.asarray(block["bootstrap"]["rho"], dtype=float) - np.asarray(reference["bootstrap"]["rho"], dtype=float)
        contrasts.append({"threshold": threshold, "reference_threshold": 2,
                          "observed_difference": observed,
                          "observed_reasons": [None if math.isfinite(value) else "UNAVAILABLE_THRESHOLD_COMPONENT" for value in observed],
                          "bootstrap": {"difference": replicas,
                                        "reasons": [[None if math.isfinite(value) else "UNAVAILABLE_THRESHOLD_COMPONENT" for value in row] for row in replicas],
                                        "summary": _sufficiency_summary(replicas)}})
    return contrasts


def analyze_annotation_sufficiency_dataset(
    dataset_id: str,
    document_sums: np.ndarray,
    document_counts: np.ndarray,
    metric_values: np.ndarray,
    model_ids: Sequence[str],
    configuration_ids: Sequence[str],
    population_size: int,
    *,
    metric_ids: Sequence[str] = D269_METRIC_IDS,
    thresholds: Sequence[int] = (2, 5, 10),
    grid: Sequence[int] = D269_SUBSET_SIZES,
    subset_attempts: int = 1000,
    bootstrap_attempts: int = BOOTSTRAP_REPLICAS,
    minimum_models: int = MIN_DATASET_MODELS,
    minimum_configuration_seeds: int = MIN_CONFIGURATION_SEEDS,
    waves: Mapping[str, Sequence[int]] | None = None,
    fixed_model_mask: Sequence[bool] | None = None,
    retained_randomization: Mapping | None = None,
) -> dict:
    """Conditional subset diagnostics and fixed-attempt document uncertainty.

    Sums/counts are (threshold, document, model); metric columns are already
    oriented bigger-is-better, with negative full-validation perplexity last.
    Optional budgets support small deterministic fixtures; production callers
    must enforce the frozen study contract before invoking this kernel. Optional
    waves select document indices for point diagnostics using the final mask;
    they never draw additional bootstrap samples. A frozen mask is applied
    exactly; included models must remain complete. Retained randomization uses
    the unchanged D277 randomization mapping and never creates new draws.
    """
    sums = np.asarray(document_sums, dtype=float)
    counts = np.asarray(document_counts, dtype=float)
    metrics = np.asarray(metric_values, dtype=float)
    if dataset_id not in D250_ANALYSIS_CONTEXT.primary_dataset_ids:
        raise ValueError("unknown D269 dataset")
    if sums.ndim != 3 or sums.shape != counts.shape or sums.shape[0] != len(thresholds):
        raise ValueError("document sums/counts shape differs")
    _, n, model_count = sums.shape
    retained = fixed_model_mask is not None or retained_randomization is not None
    extended = waves is not None or 1 in thresholds or retained
    if (n < 2 or population_size < n or metrics.shape != (model_count, len(metric_ids))
            or len(model_ids) != model_count or len(set(model_ids)) != model_count
            or len(configuration_ids) != model_count or subset_attempts < 1 or bootstrap_attempts < 1
            or not grid or any(size < 1 or size > n for size in grid)
            or not np.isfinite(sums).all() or not np.isfinite(counts).all()
            or np.any(counts < 0) or np.any(counts != np.floor(counts))
            or np.any((counts == 0) & (sums != 0))):
        raise ValueError("invalid annotation sufficiency inputs")
    if extended and not retained and 2 not in thresholds:
        raise ValueError("D277 requires reference threshold 2")
    if waves is not None and any(
        not isinstance(wave_id, str) or not wave_id or len(set(indices)) != len(indices)
        or any(not isinstance(index, (int, np.integer)) or isinstance(index, bool)
               or index < 0 or index >= n for index in indices)
        for wave_id, indices in waves.items()
    ):
        raise ValueError("invalid annotation wave indices")
    complete = np.isfinite(metrics).all(axis=1) & (counts.sum(axis=1) > 0).all(axis=0)
    mask = complete
    if fixed_model_mask is not None:
        mask = np.asarray(fixed_model_mask)
        if mask.shape != (model_count,) or mask.dtype.kind != "b":
            raise ValueError("fixed model mask must be an exact boolean model roster")
        if np.any(mask & ~complete):
            raise ValueError("included frozen model is incomplete at full sample")
    configurations = tuple(dict.fromkeys(configuration_ids))
    configuration_counts = {config: sum(bool(keep) and actual == config for keep, actual in zip(mask, configuration_ids))
                            for config in configurations}
    support_ok = int(mask.sum()) >= max(2, minimum_models) and all(
        value >= minimum_configuration_seeds for value in configuration_counts.values())
    exclusion_reasons = [{"model_id": model_ids[index], "reasons":
                          (["NONFINITE_FIXED_METRIC"] if not np.isfinite(metrics[index]).all() else [])
                          + [f"ZERO_FULL_CHAIN_COUNT_THRESHOLD_{thresholds[t]}" for t in range(len(thresholds))
                             if counts[t, :, index].sum() == 0]}
                         for index in range(model_count) if not mask[index]]
    sums, counts, metrics = sums[:, :, mask], counts[:, :, mask], metrics[mask]
    children = np.random.SeedSequence(BOOTSTRAP_SEED).spawn(len(D250_ANALYSIS_CONTEXT.primary_dataset_ids))
    streams = children[D250_ANALYSIS_CONTEXT.primary_dataset_ids.index(dataset_id)].spawn(3)
    if retained_randomization is None:
        subset_rng, half_rng, bootstrap_rng = [np.random.Generator(np.random.PCG64(child)) for child in streams]
        permutations = np.array([subset_rng.permutation(n) for _ in range(subset_attempts)])
        half_permutations = np.array([half_rng.permutation(n) for _ in range(subset_attempts)])
        multiplicities = bootstrap_rng.multinomial(n - 1, np.full(n, 1.0 / n), size=bootstrap_attempts)
    else:
        expected_provenance = {
            "seed": BOOTSTRAP_SEED, "generator": "PCG64",
            "spawn_key": list(children[D250_ANALYSIS_CONTEXT.primary_dataset_ids.index(dataset_id)].spawn_key),
            "stream_order": ["subsets", "halves", "bootstrap"],
            "checksum_encoding": "C-order little-endian int64 draws, float64 weights",
        }
        if (not isinstance(retained_randomization, Mapping)
                or any(retained_randomization.get(key) != value for key, value in expected_provenance.items())
                or type(retained_randomization.get("seed")) is not int
                or any(type(value) is not int for value in retained_randomization.get("spawn_key", []))):
            raise ValueError("retained randomization provenance differs")
        arrays = []
        for key, attempts in (("subset_permutations", subset_attempts),
                              ("half_permutations", subset_attempts),
                              ("bootstrap_multiplicities", bootstrap_attempts)):
            array = np.asarray(retained_randomization.get(key))
            if (array.shape != (attempts, n) or array.dtype.kind not in "iu"
                    or np.any(array < 0) or np.any(array >= n)):
                raise ValueError(f"invalid retained randomization {key}")
            array = array.astype(np.int64)
            if key == "bootstrap_multiplicities":
                valid = np.all(array.sum(axis=1) == n - 1)
            else:
                valid = np.all(np.sort(array, axis=1) == np.arange(n))
            if not valid:
                raise ValueError(f"invalid retained randomization {key}")
            arrays.append(array)
        permutations, half_permutations, multiplicities = arrays
    weights = annotation_sufficiency_weights(multiplicities, population_size)
    draw_hashes = {"subsets": sha256(permutations.astype("<i8").tobytes()).hexdigest(),
                   "halves": sha256(half_permutations.astype("<i8").tobytes()).hexdigest(),
                   "bootstrap_counts": sha256(multiplicities.astype("<i8").tobytes()).hexdigest(),
                   "bootstrap_weights": sha256(weights.astype("<f8").tobytes()).hexdigest()}
    if retained_randomization is not None and retained_randomization.get("checksums") != draw_hashes:
        raise ValueError("retained randomization checksums differ")
    blocks = []
    for threshold_index, threshold in enumerate(thresholds):
        numerator, denominator = sums[threshold_index], counts[threshold_index]
        full_counts = denominator.sum(axis=0)
        full_scores = np.divide(numerator.sum(axis=0), full_counts, out=np.full_like(full_counts, np.nan), where=full_counts > 0)
        observed, observed_reasons = _sufficiency_correlations(full_scores[None, :], metrics, support_ok)
        observed = observed[0]
        blocks_for_subsets = []
        for size in grid:
            selected = permutations[:, :size]
            selected_counts = denominator[selected].sum(axis=1)
            selected_sums = numerator[selected].sum(axis=1)
            scores = np.divide(selected_sums, selected_counts, out=np.full_like(selected_sums, np.nan), where=selected_counts > 0)
            if size == n:
                scores[:] = full_scores
                selected_counts[:] = full_counts
            rho, reasons = _sufficiency_correlations(scores, metrics, support_ok)
            rank_stability, rank_reasons = _sufficiency_correlations(scores, full_scores[:, None], support_ok)
            ranking_stability, ranking_reasons = _sufficiency_correlations(rho, observed[:, None], np.isfinite(observed).all(), "UNAVAILABLE_METRIC_CORRELATION", "UNAVAILABLE_OBSERVED_METRIC_RANKING")
            blocks_for_subsets.append({"n": size, "self_match_tautology": size == n,
                "rho": rho, "reasons": reasons, "reason_counts": dict(Counter(reason for row in reasons for reason in row if reason)), "summary": _sufficiency_summary(rho, observed),
                "model_rank_stability": rank_stability[:, 0], "model_rank_reasons": rank_reasons,
                "model_rank_summary": _sufficiency_summary(rank_stability),
                "metric_rank_stability": ranking_stability[:, 0], "metric_rank_reasons": ranking_reasons,
                "metric_rank_summary": _sufficiency_summary(ranking_stability),
                "chain_counts": selected_counts})
        halves = []
        half_scores = []
        for selected in (half_permutations[:, :n // 2], half_permutations[:, n // 2:]):
            selected_counts = denominator[selected].sum(axis=1)
            selected_sums = numerator[selected].sum(axis=1)
            scores = np.divide(selected_sums, selected_counts, out=np.full_like(selected_sums, np.nan), where=selected_counts > 0)
            rho, reasons = _sufficiency_correlations(scores, metrics, support_ok)
            half_model_rank, half_model_reasons = _sufficiency_correlations(scores, full_scores[:, None], support_ok)
            half_metric_rank, half_metric_reasons = _sufficiency_correlations(rho, observed[:, None], np.isfinite(observed).all(), "UNAVAILABLE_METRIC_CORRELATION", "UNAVAILABLE_OBSERVED_METRIC_RANKING")
            halves.append({"model_rank_stability": half_model_rank[:, 0], "model_rank_reasons": half_model_reasons,
                           "metric_rank_stability": half_metric_rank[:, 0], "metric_rank_reasons": half_metric_reasons,
                           "model_rank_summary": _sufficiency_summary(half_model_rank),
                           "metric_rank_summary": _sufficiency_summary(half_metric_rank),
                           "rho": rho, "reasons": reasons, "reason_counts": dict(Counter(reason for row in reasons for reason in row if reason)), "chain_counts": selected_counts,
                           "summary": _sufficiency_summary(rho, observed)})
            half_scores.append(scores)
        # Paired agreement compares the two disjoint halves of each one draw.
        model_agreement, _, _ = _replica_rho(half_scores[0], np.nan_to_num(half_scores[1])) if metrics.shape[0] else (np.full(subset_attempts, np.nan), None, None)
        valid_halves = np.isfinite(half_scores[0]).all(axis=1) & np.isfinite(half_scores[1]).all(axis=1)
        valid_halves &= np.ptp(np.nan_to_num(half_scores[0]), axis=1) > 0 if metrics.shape[0] else False
        valid_halves &= np.ptp(np.nan_to_num(half_scores[1]), axis=1) > 0 if metrics.shape[0] else False
        model_agreement[~valid_halves | (not support_ok)] = np.nan
        metric_agreement, _, _ = _replica_rho(np.nan_to_num(halves[0]["rho"]), np.nan_to_num(halves[1]["rho"]))
        valid_metrics = np.isfinite(halves[0]["rho"]).all(axis=1) & np.isfinite(halves[1]["rho"]).all(axis=1)
        valid_metrics &= (np.ptp(np.nan_to_num(halves[0]["rho"]), axis=1) > 0) & (np.ptp(np.nan_to_num(halves[1]["rho"]), axis=1) > 0)
        metric_agreement[~valid_metrics] = np.nan
        weighted_counts = weights @ denominator
        weighted_sums = weights @ numerator
        weighted_scores = np.divide(weighted_sums, weighted_counts, out=np.full_like(weighted_sums, np.nan), where=weighted_counts > 0)
        if population_size == n:
            weighted_scores[:] = full_scores
        bootstrap_rho, bootstrap_reasons = _sufficiency_correlations(weighted_scores, metrics, support_ok)
        bootstrap_model_rank, bootstrap_model_reasons = _sufficiency_correlations(weighted_scores, full_scores[:, None], support_ok)
        bootstrap_metric_rank, bootstrap_metric_reasons = _sufficiency_correlations(bootstrap_rho, observed[:, None], np.isfinite(observed).all(), "UNAVAILABLE_METRIC_CORRELATION", "UNAVAILABLE_OBSERVED_METRIC_RANKING")
        blocks.append({"threshold": threshold, "observed_rho": observed,
                       "observed_reasons": observed_reasons[0], "full_scores": full_scores,
                       "full_chain_counts": full_counts, "subsets": blocks_for_subsets,
                       "halves": {"sides": halves, "model_rank_agreement": model_agreement,
                                  "metric_rank_agreement": metric_agreement,
                                  "model_rank_summary": _sufficiency_summary(model_agreement),
                                  "model_rank_reasons": [None if good else "UNAVAILABLE_OR_CONSTANT_HALF_MODEL_SCORES" for good in np.isfinite(model_agreement)],
                                  "metric_rank_reasons": [None if good else "UNAVAILABLE_OR_CONSTANT_HALF_METRIC_CORRELATIONS" for good in np.isfinite(metric_agreement)],
                                  "metric_rank_summary": _sufficiency_summary(metric_agreement),
                                  "absolute_rho_difference": np.abs(halves[0]["rho"] - halves[1]["rho"])},
                       "bootstrap": {"model_rank_stability": bootstrap_model_rank[:, 0], "model_rank_reasons": bootstrap_model_reasons,
                                     "metric_rank_stability": bootstrap_metric_rank[:, 0], "metric_rank_reasons": bootstrap_metric_reasons,
                                     "model_rank_summary": _sufficiency_summary(bootstrap_model_rank),
                                     "metric_rank_summary": _sufficiency_summary(bootstrap_metric_rank),
                                     "rho": bootstrap_rho, "reasons": bootstrap_reasons,
                                     "reason_counts": dict(Counter(reason for row in bootstrap_reasons for reason in row if reason)),
                                     "summary": _sufficiency_summary(bootstrap_rho)}})
        if waves is not None:
            wave_blocks = []
            for wave_id, indices in waves.items():
                wave_counts = denominator[list(indices)].sum(axis=0)
                wave_sums = numerator[list(indices)].sum(axis=0)
                wave_scores = np.divide(wave_sums, wave_counts, out=np.full_like(wave_sums, np.nan), where=wave_counts > 0)
                wave_rho, wave_reasons = _sufficiency_correlations(wave_scores[None, :], metrics, support_ok)
                wave_blocks.append({"wave_id": wave_id, "sample_size": len(indices),
                                    "observed_rho": wave_rho[0], "observed_reasons": wave_reasons[0],
                                    "full_scores": wave_scores, "full_chain_counts": wave_counts})
            blocks[-1]["waves"] = wave_blocks
    result = {"schema": "intracoh-annotation-sufficiency-d281-1" if retained else "intracoh-annotation-sufficiency-d277-1" if extended else "intracoh-annotation-sufficiency-d269-1", "dataset_id": dataset_id,
        "quality_accepted": False, "metric_ids": list(metric_ids), "thresholds": list(thresholds),
        "population_size": population_size, "sample_size": n,
        "support": {"complete_mask": mask.tolist(), "model_ids": list(model_ids),
                    "included_model_ids": [model_id for model_id, keep in zip(model_ids, mask) if keep],
                    "configuration_counts": configuration_counts, "complete_count": int(mask.sum()),
                    "available": support_ok, "exclusion_reasons": exclusion_reasons},
        "randomization": {"seed": BOOTSTRAP_SEED, "generator": "PCG64",
                          "spawn_key": list(children[D250_ANALYSIS_CONTEXT.primary_dataset_ids.index(dataset_id)].spawn_key),
                          "stream_order": ["subsets", "halves", "bootstrap"], "checksums": draw_hashes,
                          "checksum_encoding": "C-order little-endian int64 draws, float64 weights",
                          "subset_permutations": permutations, "half_permutations": half_permutations,
                          "bootstrap_multiplicities": multiplicities},
        "interpretation": {"bootstrap": "approximate document uncertainty conditional on fixed models, metrics and LLM labels",
                           "percentile_method": "linear", "bootstrap_attempts": bootstrap_attempts,
                           "top_up": False, "subset_frame_size": n,
                           "repeated_subsets_are_not_new_observations": True,
                           "self_match_is_not_sufficiency_evidence": True}, "blocks": blocks}
    if extended:
        if 2 in thresholds:
            result["threshold_contrasts"] = _sufficiency_threshold_contrasts(blocks)
        result["half_sample_sizes"] = [n // 2, n - n // 2]
        result["wave_document_indices"] = dict(waves) if waves is not None else {}
    return _sufficiency_json(result)


def analyze_annotation_sufficiency_cross(dataset_results: Sequence[Mapping]) -> dict:
    """Equal seven-corpus means, pairing the corresponding attempt indices."""
    if tuple(result["dataset_id"] for result in dataset_results) != D250_ANALYSIS_CONTEXT.primary_dataset_ids:
        raise ValueError("D269 cross analysis requires all seven corpora in frozen order")
    first = dataset_results[0]
    if any(result["metric_ids"] != first["metric_ids"] or result["thresholds"] != first["thresholds"]
           for result in dataset_results):
        raise ValueError("D269 dataset axes differ")
    sample_sizes = [result["sample_size"] for result in dataset_results]
    retained = any(result["schema"] == "intracoh-annotation-sufficiency-d281-1" for result in dataset_results)
    extended = retained or any(result["schema"] == "intracoh-annotation-sufficiency-d277-1" for result in dataset_results) or len(set(sample_sizes)) > 1
    blocks = []
    for t, threshold in enumerate(first["thresholds"]):
        components = [result["blocks"][t] for result in dataset_results]
        observed = np.mean(np.asarray([block["observed_rho"] for block in components], dtype=float), axis=0)
        subsets = []
        sizes = [row["n"] for row in components[0]["subsets"]]
        if extended:
            sizes = sorted(set.intersection(*(set(row["n"] for row in block["subsets"]) for block in components)) & set(range(1, 101)))
        elif any([row["n"] for row in block["subsets"]] != sizes for block in components):
            raise ValueError("D269 subset grids differ")
        for size in sizes:
            rho = np.mean(np.asarray([next(row["rho"] for row in block["subsets"] if row["n"] == size) for block in components], dtype=float), axis=0)
            stability, reasons = _sufficiency_correlations(rho, observed[:, None], np.isfinite(observed).all(), "UNAVAILABLE_METRIC_CORRELATION", "UNAVAILABLE_OBSERVED_METRIC_RANKING")
            subsets.append({"n": size, "rho": rho, "reasons": [[None if math.isfinite(value) else "MISSING_CORPUS_COMPONENT" for value in row] for row in rho],
                            "summary": _sufficiency_summary(rho, observed),
                            "unavailable_reason": "MISSING_CORPUS_COMPONENT",
                            "self_match_tautology": all(size == full_size for full_size in sample_sizes),
                            "metric_rank_stability": stability[:, 0], "metric_rank_reasons": reasons,
                            "metric_rank_summary": _sufficiency_summary(stability)})
        bootstrap_rho = np.mean(np.asarray([block["bootstrap"]["rho"] for block in components], dtype=float), axis=0)
        bootstrap_metric_rank, bootstrap_metric_reasons = _sufficiency_correlations(bootstrap_rho, observed[:, None], np.isfinite(observed).all(), "UNAVAILABLE_METRIC_CORRELATION", "UNAVAILABLE_OBSERVED_METRIC_RANKING")
        sides = []
        for side in (0, 1):
            rho = np.mean(np.asarray([block["halves"]["sides"][side]["rho"] for block in components], dtype=float), axis=0)
            side_rank, side_reasons = _sufficiency_correlations(rho, observed[:, None], np.isfinite(observed).all(), "UNAVAILABLE_METRIC_CORRELATION", "UNAVAILABLE_OBSERVED_METRIC_RANKING")
            sides.append({"rho": rho, "reasons": [[None if math.isfinite(value) else "MISSING_CORPUS_COMPONENT" for value in row] for row in rho],
                          "summary": _sufficiency_summary(rho, observed),
                          "metric_rank_stability": side_rank[:, 0], "metric_rank_reasons": side_reasons,
                          "metric_rank_summary": _sufficiency_summary(side_rank)})
        metric_agreement, constant_first, constant_second = _replica_rho(np.nan_to_num(sides[0]["rho"]), np.nan_to_num(sides[1]["rho"]))
        valid_halves = np.isfinite(sides[0]["rho"]).all(axis=1) & np.isfinite(sides[1]["rho"]).all(axis=1)
        metric_agreement[~valid_halves | constant_first | constant_second] = np.nan
        blocks.append({"threshold": threshold, "observed_rho": observed, "subsets": subsets,
                       "bootstrap": {"rho": bootstrap_rho,
                                     "reasons": [[None if math.isfinite(value) else "MISSING_CORPUS_COMPONENT" for value in row] for row in bootstrap_rho],
                                     "summary": _sufficiency_summary(bootstrap_rho),
                                     "metric_rank_stability": bootstrap_metric_rank[:, 0], "metric_rank_reasons": bootstrap_metric_reasons,
                                     "metric_rank_summary": _sufficiency_summary(bootstrap_metric_rank),
                                     "unavailable_reason": "MISSING_CORPUS_COMPONENT"},
                       "halves": {"sides": sides, "metric_rank_agreement": metric_agreement,
                                  "metric_rank_reasons": [None if good else "UNAVAILABLE_OR_CONSTANT_HALF_METRIC_CORRELATIONS" for good in np.isfinite(metric_agreement)],
                                  "metric_rank_summary": _sufficiency_summary(metric_agreement),
                                  "absolute_rho_difference": np.abs(sides[0]["rho"] - sides[1]["rho"])}})
        if extended:
            for subset in subsets:
                subset["sample_sizes"] = [subset["n"]] * len(dataset_results)
            blocks[-1]["sample_sizes"] = sample_sizes
            blocks[-1]["bootstrap"]["sample_sizes"] = sample_sizes
            for side, row in enumerate(sides):
                row["sample_sizes"] = [size // 2 if side == 0 else size - size // 2 for size in sample_sizes]
            wave_ids = tuple(dict.fromkeys(row["wave_id"] for block in components for row in block.get("waves", [])))
            wave_blocks = []
            for wave_id in wave_ids:
                wave_components = [next((row for row in block.get("waves", []) if row["wave_id"] == wave_id), None) for block in components]
                wave_rho = np.mean(np.asarray([row["observed_rho"] if row is not None else [np.nan] * len(first["metric_ids"]) for row in wave_components], dtype=float), axis=0)
                wave_blocks.append({"wave_id": wave_id,
                                    "sample_sizes": [row["sample_size"] if row is not None else None for row in wave_components],
                                    "observed_rho": wave_rho,
                                    "observed_reasons": [None if math.isfinite(value) else "MISSING_CORPUS_COMPONENT" for value in wave_rho]})
            blocks[-1]["waves"] = wave_blocks
    result = {"schema": "intracoh-annotation-sufficiency-cross-d281-1" if retained else "intracoh-annotation-sufficiency-cross-d277-1" if extended else "intracoh-annotation-sufficiency-cross-d269-1",
        "dataset_id": "seven-corpus-mean", "dataset_ids": [result["dataset_id"] for result in dataset_results],
        "metric_ids": first["metric_ids"], "thresholds": first["thresholds"], "quality_accepted": False,
        "missing_policy": "any missing corpus makes the seven-corpus mean unavailable", "blocks": blocks}
    if extended:
        result["sample_sizes"] = sample_sizes
        if 2 in first["thresholds"]:
            result["threshold_contrasts"] = _sufficiency_threshold_contrasts(blocks)
    return _sufficiency_json(result)


# D283 coordinates preserve registry order; historical roles remain unchanged.
D283_METRIC_IDS = tuple(
    metric_id for metric_id in MODEL_SCORE_METRIC_IDS
    if metric_id != "validation_perplexity" and not metric_id.startswith("topic_diversity_")
) + ("negative_validation_perplexity",)
D283_PARAMETRIC_PAIRS = tuple(
    (f"{family}_top{first}", f"{family}_top{second}")
    for family in ("standard_npmi", "standard_umass", "roder_cv", "standard_uci_pmi")
    for first, second in ((10, 20), (10, 50), (10, 100), (20, 50), (20, 100), (50, 100))
) + tuple(
    (f"weighted_phi_{association}", f"weighted_posterior_{association}")
    for association in ("pmi", "ppmi", "npmi")
) + tuple(
    (f"weighted_{method}_{first}", f"weighted_{method}_{second}")
    for method in ("phi", "posterior")
    for first, second in (("pmi", "ppmi"), ("pmi", "npmi"), ("ppmi", "npmi"))
)


def analyze_expanded_metric_inference(
    observed: np.ndarray, replicas: np.ndarray, *,
    metric_ids: Sequence[str] = D283_METRIC_IDS,
    required_replicas: int = BOOTSTRAP_REPLICAS,
    formal: bool = False,
    attempt_ids: Sequence[int] | None = None,
    pointwise_policy: str = "joint_selection",
    joint_available_mask: Sequence[bool] | None = None,
) -> dict:
    """Pointwise summaries and optional single-family Holm/max-T inference.

    Ordinary pointwise and formal inference use the first jointly finite attempts
    after alignment. Fixed-attempt LLM pointwise summaries retain conditional
    coordinate availability, independently of formal-family readiness.
    Production uses exactly 9999 replicas; smaller budgets are fixture-only.
    """
    point = np.asarray(observed, dtype=float)
    draws = np.asarray(replicas, dtype=float)
    ids = np.arange(len(draws)) if attempt_ids is None else np.asarray(attempt_ids)
    if ids.size == 0:
        ids = ids.astype(np.int64)
    if (point.shape != (len(metric_ids),) or draws.ndim != 2
            or draws.shape[1] != len(metric_ids) or ids.shape != (len(draws),)
            or ids.dtype.kind not in "iu" or len(set(ids.tolist())) != len(ids)
            or len(set(metric_ids)) != len(metric_ids) or required_replicas < 2
            or pointwise_policy not in ("joint_selection", "fixed_attempts")):
        raise ValueError("expanded inference axes differ")
    joint = np.isfinite(draws).all(axis=1)
    if joint_available_mask is not None:
        shared = np.asarray(joint_available_mask)
        if shared.shape != joint.shape or shared.dtype.kind != "b":
            raise ValueError("expanded joint availability axes differ")
        joint &= shared
    selected = np.flatnonzero(joint)[:required_replicas]
    ready = np.isfinite(point).all() and len(selected) == required_replicas
    used = draws if pointwise_policy == "fixed_attempts" else draws[selected] if ready else draws[:0]
    result = {"formal": formal, "status": VALID if ready else UNSTABLE_BOOTSTRAP,
              "pointwise_policy": pointwise_policy,
              "joint_available_mask": joint.tolist(), "attempt_ids": ids,
              "selected_attempt_ids": ids[selected] if ready else [],
              "required_replicas": required_replicas,
              "pointwise": _sufficiency_summary(used),
              "holm": [], "max_t": [], "max_t_status": NOT_RUN}
    pairs = [(first, second) for first, second in D283_PARAMETRIC_PAIRS
             if first in metric_ids and second in metric_ids]
    parametric = []
    for first, second in pairs:
        i, j = metric_ids.index(first), metric_ids.index(second)
        difference = used[:, i] - used[:, j]
        parametric.append({"first_metric_id": first, "second_metric_id": second,
                           "point_difference": point[i] - point[j],
                           "pointwise": _sufficiency_summary(difference)})
    result["parametric_contrasts"] = parametric
    if formal and ready:
        # Formal families always use jointly valid replicas, including LLM blocks.
        used = draws[selected]
        raw = {name: (1.0 if point[i] <= 0 else
                     (1 + int(np.count_nonzero(used[:, i] - point[i] >= point[i]))) / (required_replicas + 1))
               for i, name in enumerate(metric_ids)}
        adjusted = _holm(raw, metric_ids)
        result["holm"] = [{"metric_id": name, "positive_one_sided_p": raw[name],
                           "holm_p": adjusted[name]} for name in metric_ids]
        estimates = tuple(MetricEstimate(name, "maximize", (), float(point[i]), None, None, None, None, None)
                          for i, name in enumerate(metric_ids))
        # Reuse the historical all-unordered-pairs studentization and degeneracy rule.
        packed = np.repeat(used[:, None, :], len(PRIMARY_DATASET_IDS) + 1, axis=1)
        contrasts, degenerate, dominance, undominated, unique = _superiority(estimates, packed, metric_ids=metric_ids)
        result.update({"max_t": [row.to_dict() for row in contrasts],
                       "max_t_status": DEGENERATE_MAXT if degenerate else VALID,
                       "degenerate_pairs": degenerate, "dominance": dominance,
                       "undominated": undominated, "unique_best": unique})
        by_pair = {(row.first_metric_id, row.second_metric_id): row for row in contrasts}
        for row in parametric:
            key = row["first_metric_id"], row["second_metric_id"]
            reverse = key not in by_pair
            contrast = by_pair[key[::-1] if reverse else key]
            lower, upper = contrast.simultaneous_lower, contrast.simultaneous_upper
            row["simultaneous_lower"] = -upper if reverse and upper is not None else lower
            row["simultaneous_upper"] = -lower if reverse and lower is not None else upper
    return _sufficiency_json(result)


def analyze_expanded_reference_dataset(
    dataset_id: str, document_sums: np.ndarray, document_counts: np.ndarray,
    metric_values: np.ndarray, model_ids: Sequence[str], configuration_ids: Sequence[str], *,
    reference_ids: Sequence[str], perplexity_log_likelihood: np.ndarray,
    perplexity_normalizers: np.ndarray, fixed_model_mask: Sequence[bool] | None = None,
    bootstrap_attempts: int = BOOTSTRAP_MAX_ATTEMPTS,
    minimum_models: int = MIN_DATASET_MODELS,
    minimum_configuration_seeds: int = MIN_CONFIGURATION_SEEDS,
) -> dict:
    """Paired ordinary-document bootstrap, with dynamic validation perplexity.

    All arrays follow the explicit model roster. Sums/counts have axes
    (reference, document, model), perplexity contributions (document, model).
    Input coherence coordinates are already oriented bigger-is-better. The last
    coordinate is replaced by corrected raw-contribution perplexity, including
    at the observed point. Raw attempts remain un-compacted; local summaries are
    labelled separately from the common selection reported by cross inference.
    """
    sums, counts = np.asarray(document_sums, dtype=float), np.asarray(document_counts, dtype=float)
    metrics = np.asarray(metric_values, dtype=float).copy()
    logs = np.asarray(perplexity_log_likelihood, dtype=float)
    norms = np.asarray(perplexity_normalizers, dtype=float)
    if dataset_id not in D250_ANALYSIS_CONTEXT.primary_dataset_ids:
        raise ValueError("unknown expanded dataset")
    if sums.ndim != 3 or sums.shape != counts.shape:
        raise ValueError("expanded document axes differ")
    r, n, m = sums.shape
    if (r != len(reference_ids) or len(set(reference_ids)) != r or n < 1
            or metrics.shape != (m, len(D283_METRIC_IDS)) or logs.shape != (n, m)
            or norms.shape != logs.shape or len(model_ids) != m or len(set(model_ids)) != m
            or len(configuration_ids) != m or bootstrap_attempts < 1
            or not np.isfinite(sums).all() or not np.isfinite(counts).all()
            or np.any(counts < 0) or np.any(counts != np.floor(counts))
            or np.any((counts == 0) & (sums != 0)) or np.any(norms < 0)):
        raise ValueError("invalid expanded reference inputs")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        metrics[:, -1] = -np.exp(-logs.sum(axis=0) / norms.sum(axis=0))
    complete = np.isfinite(metrics).all(axis=1) & (counts.sum(axis=1) > 0).all(axis=0)
    complete &= np.isfinite(logs).all(axis=0) & np.isfinite(norms).all(axis=0) & (norms.sum(axis=0) > 0)
    mask = complete if fixed_model_mask is None else np.asarray(fixed_model_mask)
    if mask.shape != (m,) or mask.dtype.kind != "b" or np.any(mask & ~complete):
        raise ValueError("expanded fixed model roster is incomplete")
    configurations = tuple(dict.fromkeys(configuration_ids))
    config_counts = {config: sum(bool(keep) and actual == config for keep, actual in zip(mask, configuration_ids))
                     for config in configurations}
    supported = int(mask.sum()) >= max(2, minimum_models) and all(
        count >= minimum_configuration_seeds for count in config_counts.values())
    sums, counts, metrics, logs, norms = sums[:, :, mask], counts[:, :, mask], metrics[mask], logs[:, mask], norms[:, mask]
    children = _bootstrap_children(D250_ANALYSIS_CONTEXT)
    child = children[D250_ANALYSIS_CONTEXT.primary_dataset_ids.index(dataset_id)]
    rng = np.random.Generator(np.random.PCG64(child))
    checksum = sha256()
    rho = np.full((r, bootstrap_attempts, len(D283_METRIC_IDS)), np.nan)
    observed = []
    for side in range(r):
        den = counts[side].sum(axis=0)
        score = np.divide(sums[side].sum(axis=0), den, out=np.full_like(den, np.nan), where=den > 0)
        observed.append(_sufficiency_correlations(score[None, :], metrics, supported)[0][0])
    # Chunking matches the historical PCG64 integers stream without retaining draws.
    for start in range(0, bootstrap_attempts, 64):
        stop = min(start + 64, bootstrap_attempts)
        draw = rng.integers(0, n, size=(stop - start, n), dtype=np.int64, endpoint=False)
        checksum.update(draw.astype("<i8").tobytes())
        multiplicities = np.zeros((len(draw), n), dtype=np.int64)
        np.add.at(multiplicities, (np.repeat(np.arange(len(draw)), n), draw.ravel()), 1)
        metric_den = multiplicities @ norms
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dynamic = -np.exp(-(multiplicities @ logs) / metric_den)
        dynamic[metric_den <= 0] = np.nan
        for side in range(r):
            den = multiplicities @ counts[side]
            score = np.divide(multiplicities @ sums[side], den, out=np.full_like(den, np.nan), where=den > 0)
            values, _ = _sufficiency_correlations(score, metrics, supported)
            if supported:
                corr, constant_metric, constant_reference = _replica_rho(np.nan_to_num(dynamic), np.nan_to_num(score))
                good = (np.isfinite(dynamic).all(axis=1) & np.isfinite(score).all(axis=1)
                        & ~constant_metric & ~constant_reference)
                values[:, -1] = np.where(good, corr, np.nan)
            rho[side, start:stop] = values
    blocks = []
    baseline = reference_ids.index("tfidf") if "tfidf" in reference_ids else None
    for side, name in enumerate(reference_ids):
        paired = baseline is not None and side != baseline
        joint = np.isfinite(rho[side]).all(axis=1)
        if paired:
            joint &= np.isfinite(rho[baseline]).all(axis=1)
            joint &= np.isfinite(observed[baseline]).all()
        inference = analyze_expanded_metric_inference(observed[side], rho[side], joint_available_mask=joint)
        inference["selection_scope"] = "local_corpus"
        block = {"reference_id": name, "observed_rho": observed[side],
                 "bootstrap": {"rho": rho[side], "attempt_ids": np.arange(bootstrap_attempts)},
                 "inference": inference}
        if paired:
            selected = inference["selected_attempt_ids"]
            difference = rho[side] - rho[baseline]
            block["matched_tfidf"] = {"observed_rho": observed[baseline], "bootstrap_rho": rho[baseline],
                                      "pointwise": _sufficiency_summary(rho[baseline][selected]),
                                      "selected_attempt_ids": selected}
            block["paired_difference"] = {"observed_rho": np.asarray(observed[side]) - observed[baseline],
                                           "bootstrap_rho": difference,
                                           "pointwise": _sufficiency_summary(difference[selected]),
                                           "selected_attempt_ids": selected}
        blocks.append(block)
    return _sufficiency_json({"schema": "intracoh-expanded-reference-d283-1", "dataset_id": dataset_id,
        "metric_ids": D283_METRIC_IDS, "reference_ids": reference_ids,
        "support": {"model_ids": list(model_ids), "complete_mask": mask.tolist(),
                    "included_model_ids": [name for name, keep in zip(model_ids, mask) if keep],
                    "complete_count": int(mask.sum()), "configuration_counts": config_counts, "available": supported},
        "randomization": {"seed": BOOTSTRAP_SEED, "spawn_key": list(child.spawn_key),
                          "attempts": bootstrap_attempts, "draw_sha256": checksum.hexdigest(),
                          "top_up": False, "selection_scope": "local_provisional_then_common_required_corpora"}, "blocks": blocks})


def analyze_expanded_reference_cross(
    dataset_results: Sequence[Mapping], *, required_dataset_ids: Sequence[str],
    formal_reference_ids: Sequence[str] = ("tfidf",),
    required_replicas: int = BOOTSTRAP_REPLICAS,
) -> dict:
    """Equal required-corpus means with original attempt IDs aligned first."""
    if tuple(row["dataset_id"] for row in dataset_results) != tuple(required_dataset_ids) or not dataset_results:
        raise ValueError("expanded cross requires every corpus in requested order")
    if any(tuple(row["metric_ids"]) != D283_METRIC_IDS for row in dataset_results):
        raise ValueError("expanded cross metric axes differ")
    reference_ids = tuple(dict.fromkeys(name for row in dataset_results for name in row["reference_ids"]))
    blocks = []
    for name in reference_ids:
        components = [next((block for block in row["blocks"] if block["reference_id"] == name), None)
                      for row in dataset_results]
        if any(block is None for block in components):
            blocks.append({"reference_id": name, "status": METHOD_UNAVAILABLE,
                           "reason": "MISSING_REQUIRED_CORPUS", "observed_rho": [None] * len(D283_METRIC_IDS)})
            continue
        attempts = [list(block["bootstrap"]["attempt_ids"]) for block in components]
        if any(len(set(ids)) != len(ids) for ids in attempts):
            raise ValueError("duplicate expanded attempt IDs")
        # Canonical attempt order is ascending original ID, not compacted row position.
        ids = sorted(set.intersection(*(set(values) for values in attempts)))
        positions = [{value: index for index, value in enumerate(values)} for values in attempts]
        draws = np.asarray([np.asarray(block["bootstrap"]["rho"], dtype=float)[[position[value] for value in ids]]
                            for block, position in zip(components, positions)], dtype=float)
        rho = np.mean(draws, axis=0)
        observed = np.mean(np.asarray([block["observed_rho"] for block in components], dtype=float), axis=0)
        joint = np.isfinite(draws).all(axis=(0, 2))
        paired = all("paired_difference" in component for component in components)
        if paired:
            matched_draws = np.asarray([
                np.asarray(component["matched_tfidf"]["bootstrap_rho"], dtype=float)[[position[value] for value in ids]]
                for component, position in zip(components, positions)])
            matched_observed = np.asarray([component["matched_tfidf"]["observed_rho"] for component in components], dtype=float)
            joint &= np.isfinite(matched_draws).all(axis=(0, 2))
            joint &= np.isfinite(matched_observed).all()
        inference = analyze_expanded_metric_inference(observed, rho, attempt_ids=ids,
                    formal=name in formal_reference_ids, required_replicas=required_replicas,
                    joint_available_mask=joint)
        inference["selection_scope"] = "common_required_corpora"
        selected_ids = inference["selected_attempt_ids"]
        selected_id_set = set(selected_ids)
        selected = [i for i, value in enumerate(ids) if value in selected_id_set]
        selected_mask = np.zeros(len(ids), dtype=bool)
        selected_mask[selected] = True
        block = {"reference_id": name, "status": VALID if np.isfinite(observed).all() else OBSERVED_COMPONENT_UNAVAILABLE,
                 "observed_rho": observed, "bootstrap": {"rho": rho, "attempt_ids": ids}, "inference": inference,
                 "corpus_inference": {}}
        for index, (dataset, component) in enumerate(zip(dataset_results, components)):
            corpus = {"inference": analyze_expanded_metric_inference(
                component["observed_rho"], draws[index], attempt_ids=ids,
                required_replicas=required_replicas, joint_available_mask=selected_mask)}
            corpus["inference"]["selection_scope"] = "common_required_corpora"
            if paired:
                corpus["matched_tfidf"] = {"observed_rho": matched_observed[index],
                    "pointwise": _sufficiency_summary(matched_draws[index, selected]), "selected_attempt_ids": selected_ids}
                corpus["paired_difference"] = {
                    "observed_rho": np.asarray(component["observed_rho"], dtype=float) - matched_observed[index],
                    "pointwise": _sufficiency_summary((draws[index] - matched_draws[index])[selected]),
                    "selected_attempt_ids": selected_ids}
            block["corpus_inference"][dataset["dataset_id"]] = corpus
        if paired:
            difference = np.mean(np.asarray([
                np.asarray(component["paired_difference"]["bootstrap_rho"], dtype=float)[[position[value] for value in ids]]
                for component, position in zip(components, positions)]), axis=0)
            block["paired_difference"] = {
                "observed_rho": np.mean(np.asarray([component["paired_difference"]["observed_rho"] for component in components], dtype=float), axis=0),
                "bootstrap_rho": difference, "pointwise": _sufficiency_summary(difference[selected]),
                "attempt_ids": ids, "selected_attempt_ids": selected_ids}
            block["matched_tfidf"] = {
                "observed_rho": np.mean(matched_observed, axis=0),
                "bootstrap_rho": np.mean(matched_draws, axis=0),
                "pointwise": _sufficiency_summary(np.mean(matched_draws, axis=0)[selected]),
                "attempt_ids": ids, "selected_attempt_ids": selected_ids}
        blocks.append(block)
    return _sufficiency_json({"schema": "intracoh-expanded-reference-cross-d283-1",
        "dataset_ids": required_dataset_ids, "metric_ids": D283_METRIC_IDS,
        "missing_policy": "any missing required corpus makes mean unavailable", "blocks": blocks})


def analyze_expanded_descriptive_dataset(
    dataset_id: str, reference_values: np.ndarray, metric_values: np.ndarray,
    model_ids: Sequence[str], configuration_ids: Sequence[str], *, reference_ids: Sequence[str],
    fixed_model_mask: Sequence[bool] | None = None,
    minimum_models: int = MIN_DATASET_MODELS,
    minimum_configuration_seeds: int = MIN_CONFIGURATION_SEEDS,
) -> dict:
    """Fixed-model MIN_KL descriptive correlations; no inferential claims."""
    reference = np.asarray(reference_values, dtype=float)
    metrics = np.asarray(metric_values, dtype=float)
    if (reference.shape != (len(reference_ids), len(model_ids))
            or metrics.shape != (len(model_ids), len(D283_METRIC_IDS))
            or len(configuration_ids) != len(model_ids) or len(set(model_ids)) != len(model_ids)):
        raise ValueError("expanded descriptive axes differ")
    complete = np.isfinite(reference).all(axis=0) & np.isfinite(metrics).all(axis=1)
    mask = complete if fixed_model_mask is None else np.asarray(fixed_model_mask)
    if mask.shape != complete.shape or mask.dtype.kind != "b" or np.any(mask & ~complete):
        raise ValueError("expanded descriptive fixed roster is incomplete")
    counts = {config: sum(bool(keep) and actual == config for keep, actual in zip(mask, configuration_ids))
              for config in dict.fromkeys(configuration_ids)}
    supported = int(mask.sum()) >= max(2, minimum_models) and all(value >= minimum_configuration_seeds for value in counts.values())
    rho, reasons = _sufficiency_correlations(reference[:, mask], metrics[mask], supported)
    return _sufficiency_json({"dataset_id": dataset_id, "metric_ids": D283_METRIC_IDS,
        "reference_ids": reference_ids, "formal": False,
        "support": {"model_ids": model_ids, "complete_mask": mask.tolist(),
                    "complete_count": int(mask.sum()), "configuration_counts": counts, "available": supported},
        "blocks": [{"reference_id": name, "observed_rho": rho[i], "reasons": reasons[i]}
                   for i, name in enumerate(reference_ids)]})


def analyze_expanded_descriptive_cross(
    dataset_results: Sequence[Mapping], *, required_dataset_ids: Sequence[str],
) -> dict:
    """Equal-corpus descriptive mean; unavailable components never disappear."""
    if tuple(row["dataset_id"] for row in dataset_results) != tuple(required_dataset_ids) or not dataset_results:
        raise ValueError("expanded descriptive cross requires every corpus")
    first = dataset_results[0]
    if any(row["metric_ids"] != first["metric_ids"] or row["reference_ids"] != first["reference_ids"] for row in dataset_results):
        raise ValueError("expanded descriptive cross axes differ")
    return _sufficiency_json({"dataset_ids": required_dataset_ids, "metric_ids": first["metric_ids"],
        "reference_ids": first["reference_ids"], "formal": False,
        "blocks": [{"reference_id": name, "observed_rho": np.mean(np.asarray([
            row["blocks"][i]["observed_rho"] for row in dataset_results], dtype=float), axis=0)}
            for i, name in enumerate(first["reference_ids"])]})


D285_VIEWS = ("model_spearman", "configuration_median_spearman", "within_configuration_rank_pearson")
D285_THRESHOLDS = (1, 2, 3, 5, 10)


def coherence_diagnostic_correlations(feature, metrics, configurations, *, missing_reason="MISSING_MODEL_FEATURE"):
    """Three fixed-roster descriptive views; global ranks are never ranked again."""
    feature = np.asarray(feature, dtype=float)
    metrics = np.asarray(metrics, dtype=float)
    configurations = np.asarray(configurations)
    groups = [configurations == name for name in dict.fromkeys(configurations)]
    feature_missing = not np.isfinite(feature).all()
    metric_missing = ~np.isfinite(metrics).all(axis=0)
    safe_feature = np.nan_to_num(feature)
    safe_metrics = np.nan_to_num(metrics)
    medians = np.asarray([np.median(safe_feature[group]) for group in groups])
    metric_medians = np.asarray([np.median(safe_metrics[group], axis=0) for group in groups])
    output = {}
    for view, first, second in ((D285_VIEWS[0], safe_feature, safe_metrics),
                                 (D285_VIEWS[1], medians, metric_medians)):
        values, constant_feature, constant_metric = _replica_rho(first, second.T)
        reasons = [missing_reason if feature_missing else "MISSING_METRIC" if metric_missing[i]
                   else "CONSTANT_FEATURE_VECTOR" if constant_feature[i]
                   else "CONSTANT_METRIC_VECTOR" if constant_metric[i] else None for i in range(metrics.shape[1])]
        output[view] = {"values": [float(value) if reason is None else None for value, reason in zip(values, reasons)], "reasons": reasons}
    first = rankdata(safe_feature, method="average")
    second = rankdata(safe_metrics, axis=0, method="average")
    for group in groups:
        first[group] -= first[group].mean()
        second[group] -= second[group].mean(axis=0)
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second, axis=0)
    denominator = first_norm * second_norm
    values = first @ second / np.where(denominator == 0, 1, denominator)
    reasons = [missing_reason if feature_missing else "MISSING_METRIC" if metric_missing[i]
               else "CONSTANT_FEATURE_VECTOR" if first_norm == 0
               else "CONSTANT_METRIC_VECTOR" if second_norm[i] == 0 else None for i in range(metrics.shape[1])]
    output[D285_VIEWS[2]] = {"values": [float(value) if reason is None else None for value, reason in zip(values, reasons)], "reasons": reasons}
    return output


def _diagnostic_chain_reduction(rows):
    """Reduce original VALID contributions without reconstructing competitors."""
    rows = list(rows)
    by_document = {}
    for row in rows:
        by_document.setdefault(row["document_id"], []).append(row)
    counts = Counter((row["document_id"], row["assigned_topic_id"]) for row in rows)
    pair_count = sum(len(items) * (len(items) - 1) // 2 for items in by_document.values())
    collisions = sum(count * (count - 1) // 2 for count in counts.values())
    own = math.fsum(row["affinity"] for row in rows) / len(rows) if rows else None
    competitor = math.fsum(row["affinity"] - row["delta"] for row in rows) / len(rows) if rows else None
    delta = math.fsum(row["delta"] for row in rows) / len(rows) if rows else None
    if rows and not math.isclose(delta, own - competitor, rel_tol=0, abs_tol=1e-12):
        raise ValueError("D285 affinity/delta reduction invariant failed")
    return {"chain_count": len(rows), "document_count": len(by_document),
        "topic_count": len({row["assigned_topic_id"] for row in rows}),
        "theme_count": len({row["label_id"] for row in rows if row.get("label_id") is not None}),
        "singleton_document_count": sum(len(items) == 1 for items in by_document.values()),
        "mean_own_affinity": own,
        "mean_competitor_affinity": competitor,
        "chain_micro_delta": delta,
        "document_macro_delta": math.fsum(math.fsum(row["delta"] for row in items) / len(items) for items in by_document.values()) / len(by_document) if rows else None,
        "collision_pair_count": collisions, "unordered_pair_count": pair_count,
        "collision_fraction": collisions / pair_count if pair_count else None}


def analyze_coherence_diagnostics_dataset(
    dataset_id, *, model_ids, configurations, seeds, metric_ids, metric_values,
    chains_by_threshold, document_lengths, pre_model_chain_counts, model_features,
    topic_features=None, original_scores=None, original_rho=None,
):
    """D285 numeric diagnostics on the exact 24-model roster, without resampling."""
    metrics = np.asarray(metric_values, dtype=float)
    configs = tuple(dict.fromkeys(configurations))
    if (len(model_ids) != 24 or len(set(model_ids)) != 24 or len(configurations) != 24
            or len(seeds) != 24 or len(configs) != 8 or tuple(metric_ids) != D283_METRIC_IDS
            or metrics.shape != (24, len(metric_ids))):
        raise ValueError("D285 requires exact 24-model / 29-coordinate axes")
    for config in configs:
        actual = [seed for candidate, seed in zip(configurations, seeds) if candidate == config]
        if sorted(actual) != [0, 1, 2] or any(type(seed) is not int for seed in actual):
            raise ValueError("D285 configurations require exact seeds 0/1/2")
    if set(chains_by_threshold) != set(D285_THRESHOLDS) or set(document_lengths) != set(pre_model_chain_counts) or not document_lengths:
        raise ValueError("D285 threshold or document roster differs")
    tables = {}
    canonical_identities = {}
    for threshold in D285_THRESHOLDS:
        if len(chains_by_threshold[threshold]) != 24:
            raise ValueError("D285 chain roster differs")
        tables[threshold] = []
        for rows in chains_by_threshold[threshold]:
            table = {}
            for row in rows:
                key = (row["document_id"], row["chain_id"], tuple(row["positions"]))
                if key in table or row["document_id"] not in document_lengths:
                    raise ValueError("D285 duplicate or unknown chain identity")
                identity = key[:2]
                if identity in canonical_identities and canonical_identities[identity] != key[2]:
                    raise ValueError("D285 threshold chain positions changed")
                canonical_identities[identity] = key[2]
                if (len(key[2]) != row["occurrence_count"] or tuple(sorted(set(key[2]))) != key[2]
                        or any(type(position) is not int or not 0 <= position < document_lengths[row["document_id"]] for position in key[2])
                        or not 0 <= row["iv_occurrence_count"] <= row["occurrence_count"]):
                    raise ValueError("D285 chain positions or IV count differ")
                if row["status"] == CHAIN_VALID and (row["affinity"] is None or row["delta"] is None
                        or not math.isfinite(row["affinity"]) or not math.isfinite(row["delta"])
                        or row["assigned_topic_id"] is None or len(key[2]) < threshold):
                    raise ValueError("D285 invalid VALID chain")
                table[key] = row
            tables[threshold].append(table)
    valid = {threshold: [{key for key, row in table.items() if row["status"] == CHAIN_VALID}
                         for table in tables[threshold]] for threshold in D285_THRESHOLDS}
    common = set.intersection(*valid[2])
    blocks = []
    def append_block(name, reductions):
        fields = ("mean_own_affinity", "mean_competitor_affinity", "chain_micro_delta", "document_macro_delta", "collision_fraction")
        correlations = {field: coherence_diagnostic_correlations(
            [row[field] for row in reductions], metrics, configurations,
            missing_reason="EMPTY_PAIR_SUPPORT" if field == "collision_fraction" else "EMPTY_CHAIN_SUPPORT") for field in fields}
        blocks.append({"diagnostic_id": name, "reductions": reductions, "correlations": correlations})
    for threshold in D285_THRESHOLDS:
        append_block(f"original_threshold_{threshold}", [
            _diagnostic_chain_reduction(table[key] for key in sorted(keys))
            for table, keys in zip(tables[threshold], valid[threshold])])
    original_values = np.asarray([[row["chain_micro_delta"] for row in block["reductions"]] for block in blocks], dtype=float)
    original_correlations = np.asarray([block["correlations"]["chain_micro_delta"][D285_VIEWS[0]]["values"] for block in blocks], dtype=float)
    for observed, expected, label in ((original_values, original_scores, "score"), (original_correlations, original_rho, "rho")):
        if expected is not None:
            expected = np.asarray(expected, dtype=float)
            if expected.shape != observed.shape or not np.allclose(expected, observed, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError(f"D285 original {label} regression failed")
    append_block("threshold_2_common", [_diagnostic_chain_reduction(table[key] for key in sorted(common)) for table in tables[2]])
    singletons = []
    for table in tables[1]:
        source = [row for key, row in table.items() if len(key[2]) == 1]
        retained = [row for row in source if row["status"] == CHAIN_VALID]
        singletons.append({**_diagnostic_chain_reduction(retained),
            "source_chain_count": len(source), "valid_chain_count": len(retained),
            "source_reasons": dict(Counter(row.get("reason") or row["status"]
                for row in source if row["status"] != CHAIN_VALID))})
    append_block("threshold_1_singletons", singletons)
    quartiles = np.quantile(list(document_lengths.values()), [0.25, 0.5, 0.75], method="linear")
    length_groups = {doc: int(np.searchsorted(quartiles, length, side="left")) for doc, length in document_lengths.items()}
    count_groups = {doc: 0 if count == 0 else 1 if count == 1 else 2 if count == 2 else 3 if count <= 4 else 4
                    for doc, count in pre_model_chain_counts.items()}
    strata = []
    for axis, names in (("document_length", ("q1", "q2", "q3", "q4")),
                        ("pre_model_chain_count", ("0", "1", "2", "3-4", "5+")),
                        ("chain_length", ("2", "3-4", "5-9", "10+"))):
        for index, name in enumerate(names):
            selected = {key for key in common if (
                length_groups[key[0]] if axis == "document_length" else count_groups[key[0]] if axis == "pre_model_chain_count"
                else 0 if len(key[2]) == 2 else 1 if len(key[2]) <= 4 else 2 if len(key[2]) <= 9 else 3) == index}
            append_block(f"{axis}:{name}", [_diagnostic_chain_reduction(table[key] for key in sorted(selected)) for table in tables[2]])
            strata.append({"axis": axis, "stratum": name, "common_chain_count": len(selected),
                "sampled_document_count": sum((length_groups[doc] if axis == "document_length" else count_groups[doc]) == index for doc in document_lengths) if axis != "chain_length" else None})
    transitions = []
    for threshold in (1, 3, 5, 10):
        all_common = set.intersection(*(valid[2] + valid[threshold]))
        decompositions = []
        contrast = []
        for model, (base_table, target_table, base, target) in enumerate(zip(tables[2], tables[threshold], valid[2], valid[threshold])):
            base_identity = {(key[0], key[1]): key for key in base_table}
            target_identity = {(key[0], key[1]): key for key in target_table}
            if any(base_identity[identity] != target_identity[identity] for identity in base_identity.keys() & target_identity.keys()):
                raise ValueError("D285 threshold chain positions changed")
            if (threshold > 2 and not target <= base) or (threshold == 1 and not base <= target):
                raise ValueError("D285 threshold VALID support is not monotone")
            for key in base_table.keys() & target_table.keys():
                old, new = base_table[key], target_table[key]
                for field in ("iv_occurrence_count", "assigned_topic_id", "affinity"):
                    if old[field] != new[field]:
                        raise ValueError(f"D285 retained chain {field} changed")
            intersection = base & target
            for key in intersection:
                old, new = base_table[key], target_table[key]
                direction = 1 if threshold > 2 else -1
                if direction * (new["delta"] - old["delta"]) < -1e-12:
                    raise ValueError("D285 competitor/delta monotonicity violation")
            b = _diagnostic_chain_reduction(base_table[key] for key in sorted(base))
            t = _diagnostic_chain_reduction(target_table[key] for key in sorted(target))
            bc = _diagnostic_chain_reduction(base_table[key] for key in sorted(intersection))
            tc = _diagnostic_chain_reduction(target_table[key] for key in sorted(intersection))
            components = None
            if intersection:
                components = [bc["chain_micro_delta"] - b["chain_micro_delta"],
                    tc["chain_micro_delta"] - bc["chain_micro_delta"], t["chain_micro_delta"] - tc["chain_micro_delta"]]
                if not math.isclose(math.fsum(components), t["chain_micro_delta"] - b["chain_micro_delta"], rel_tol=0, abs_tol=1e-12):
                    raise ValueError("D285 exact threshold decomposition failed")
            base_docs, target_docs = ({key[0] for key in keys} for keys in (base, target))
            base_themes = {base_table[key]["label_id"] for key in base if base_table[key].get("label_id") is not None}
            target_themes = {target_table[key]["label_id"] for key in target if target_table[key].get("label_id") is not None}
            decompositions.append({"model_id": model_ids[model], "common_valid": len(intersection),
                "common_documents": len(base_docs & target_docs), "lost_documents": len(base_docs - target_docs), "gained_documents": len(target_docs - base_docs),
                "common_themes": len(base_themes & target_themes), "lost_themes": len(base_themes - target_themes), "gained_themes": len(target_themes - base_themes),
                "lost_valid": len(base - target), "gained_valid": len(target - base),
                "gained_valid_singletons": sum(len(key[2]) == 1 for key in target - base),
                "gained_valid_longer": sum(len(key[2]) > 1 for key in target - base),
                "baseline": b, "target": t, "components": components,
                "reason": None if intersection else "EMPTY_COMMON_SUPPORT"})
            contrast.append(math.fsum(target_table[key]["delta"] - base_table[key]["delta"] for key in sorted(all_common)) / len(all_common) if all_common else None)
        transitions.append({"threshold": threshold, "decompositions": decompositions,
            "all_model_common_count": len(all_common), "common_delta_contrast": contrast,
            "correlations": coherence_diagnostic_correlations(contrast, metrics, configurations, missing_reason="EMPTY_COMMON_SUPPORT")})
    features = {}
    for name, values in model_features.items():
        if np.asarray(values).shape != (24,):
            raise ValueError("D285 model feature roster differs")
        features[name] = {"values": values, "correlations": coherence_diagnostic_correlations(values, metrics, configurations)}
    support = [{"model_id": model_ids[i], "source_chain_count": len(table), "valid_chain_count": len(valid[2][i]),
                "common_chain_count": len(common), "lost_valid_chain_count": len(valid[2][i] - common),
                "source_reasons": dict(Counter(row.get("reason") or row["status"] for row in table.values() if row["status"] != CHAIN_VALID))}
               for i, table in enumerate(tables[2])]
    for i, row in enumerate(support):
        losses = Counter()
        for key in valid[2][i] - common:
            for table in tables[2]:
                if key not in table:
                    losses["ABSENT_CHAIN"] += 1
                elif table[key]["status"] != CHAIN_VALID:
                    losses[table[key].get("reason") or table[key]["status"]] += 1
        row["common_exclusion_reasons_across_models"] = dict(losses)
    return _sufficiency_json({"schema": "intracoh-coherence-diagnostics-d285-1", "dataset_id": dataset_id,
        "quality_accepted": False, "formal": False, "model_ids": model_ids, "configurations": configurations,
        "seeds": seeds, "metric_ids": metric_ids, "views": D285_VIEWS, "support": support,
        "document_length_quartiles": quartiles, "strata": strata, "blocks": blocks,
        "transitions": transitions, "features": features, "topic_features": topic_features})


def analyze_coherence_diagnostics_cross(dataset_results, *, required_dataset_ids):
    """Mean each descriptive coordinate only when all seven corpora contribute."""
    if len(required_dataset_ids) != 7 or tuple(row["dataset_id"] for row in dataset_results) != tuple(required_dataset_ids):
        raise ValueError("D285 cross requires all seven corpus units")
    first = dataset_results[0]
    results = []
    for row in dataset_results:
        if (row["metric_ids"] != first["metric_ids"] or row["views"] != first["views"]
                or [block["diagnostic_id"] for block in row["blocks"]] != [block["diagnostic_id"] for block in first["blocks"]]
                or set(row["features"]) != set(first["features"])):
            raise ValueError("D285 cross axes differ")
    axes = [(block["diagnostic_id"], field, [row["blocks"][i]["correlations"][field] for row in dataset_results])
            for i, block in enumerate(first["blocks"]) for field in block["correlations"]]
    axes += [(name, "feature", [row["features"][name]["correlations"] for row in dataset_results]) for name in first["features"]]
    axes += [(f"transition_{block['threshold']}", "common_delta_contrast", [row["transitions"][i]["correlations"] for row in dataset_results]) for i, block in enumerate(first["transitions"])]
    for name, field, correlations in axes:
        views = {}
        for view in D285_VIEWS:
            values = np.asarray([row[view]["values"] for row in correlations], dtype=float)
            complete = np.isfinite(values).all(axis=0)
            views[view] = {"values": np.where(complete, values.mean(axis=0), np.nan),
                "reasons": [None if value else "MISSING_CORPUS_COMPONENT" for value in complete]}
        results.append({"diagnostic_id": name, "field": field, "correlations": views})
    return _sufficiency_json({"schema": "intracoh-coherence-diagnostics-cross-d285-1", "dataset_ids": required_dataset_ids,
        "metric_ids": first["metric_ids"], "views": D285_VIEWS, "quality_accepted": False, "formal": False, "blocks": results})


def coherence_diagnostic_topic_features(
    phi, document_frequency, fit_document_count, saved_topic_features, nearest_js,
):
    """Numeric top-word diagnostics; ties follow serialized vocabulary order."""
    phi = np.asarray(phi, dtype=float)
    df = np.asarray(document_frequency, dtype=float)
    if (phi.ndim != 2 or phi.shape[1] != 20 or df.shape != (phi.shape[0],)
            or not np.isfinite(phi).all() or np.any(phi < 0) or np.any(phi.sum(axis=0) <= 0)
            or type(fit_document_count) is not int or fit_document_count <= 0
            or not np.isfinite(df).all() or np.any(df < 0) or np.any(df > fit_document_count)):
        raise ValueError("D285 Phi/DF axes or values differ")
    phi = phi / phi.sum(axis=0)
    topics = {"phi_hhi": np.sum(phi * phi, axis=0)}
    order = np.argsort(-phi, axis=0, kind="stable")
    for k in (10, 20, 50, 100):
        topics[f"top{k}_median_df_fraction"] = (np.median(df[order[:k]] / fit_document_count, axis=0)
            if len(phi) >= k else np.full(20, np.nan))
        for family in ("npmi", "uci_pmi"):
            name = f"standard_{family}_top{k}"
            rows = saved_topic_features.get(name, [None] * 20)
            if len(rows) != 20:
                raise ValueError("D285 saved topic roster differs")
            topics[f"{name}_valid_pair_fraction"] = [
                row["support_count"] / math.comb(k, 2) if row is not None and row["status"] == VALID and len(phi) >= k else None for row in rows]
            if any(row is not None and (type(row["support_count"]) is not int or not 0 <= row["support_count"] <= math.comb(k, 2)) for row in rows):
                raise ValueError("D285 top-word support denominator differs")
    for relevance in ("posterior", "phi"):
        variants = [saved_topic_features.get(f"weighted_{relevance}_{association}", [None] * 20) for association in ("pmi", "ppmi", "npmi")]
        if any(len(rows) != 20 for rows in variants):
            raise ValueError("D285 weighted topic roster differs")
        ratios = []
        for rows in zip(*variants):
            if any(row is None for row in rows):
                ratios.append(None)
                continue
            evidence = [(row["effective_sample_size"], row["positive_weight_occurrence_pair_count"]) for row in rows]
            if any(item != evidence[0] for item in evidence[1:]):
                raise ValueError("D285 ESS evidence differs across associations")
            ess, count = evidence[0]
            if type(count) is not int or count < 0 or (ess is not None and (not math.isfinite(ess) or ess <= 0 or ess > count + 1e-12)):
                raise ValueError("D285 ESS denominator differs")
            ratios.append(ess / count if all(row["status"] == VALID for row in rows) and ess is not None and count else None)
        topics[f"weighted_{relevance}_ess_fraction"] = ratios
    model = {}
    for name, values in topics.items():
        numeric = np.asarray(values, dtype=float)
        model[name] = float(numeric.mean()) if np.isfinite(numeric).all() else None
    model["nearest_topic_js"] = nearest_js
    if nearest_js is not None and (not math.isfinite(nearest_js) or nearest_js < 0):
        raise ValueError("D285 saved JS diversity differs")
    return _sufficiency_json({"topic_features": topics, "model_features": model})


D287_THRESHOLDS = (1, 2, 3, 5, 10)
D287_ATTEMPTS = 1000


def _selection_scores(sums, counts, selected):
    """Reduce saved contributions, retaining every one of the 24 models."""
    numerator = sums[selected].sum(axis=1)
    denominator = counts[selected].sum(axis=1)
    scores = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return scores, numerator, denominator


def _selection_correlations(scores, metrics):
    """Rank each draw once, then correlate all 29 fixed coordinates together."""
    complete = np.isfinite(scores).all(axis=1)
    metric_complete = np.isfinite(metrics).all(axis=0)
    first = rankdata(np.nan_to_num(scores), axis=1)
    first -= first.mean(axis=1, keepdims=True)
    second = rankdata(np.nan_to_num(metrics), axis=0)
    second -= second.mean(axis=0, keepdims=True)
    first_norm, second_norm = np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=0)
    denominator = first_norm[:, None] * second_norm[None, :]
    values = np.clip((first @ second) / np.where(denominator > 0, denominator, 1), -1, 1)
    reasons = [["ZERO_INCLUDED_MODEL_CHAIN_COUNT" if not complete[i] else
                "NONFINITE_FIXED_METRIC" if not metric_complete[j] else
                "CONSTANT_REFERENCE_VECTOR" if first_norm[i] == 0 else
                "CONSTANT_METRIC_VECTOR" if second_norm[j] == 0 else None
                for j in range(metrics.shape[1])] for i in range(len(scores))]
    values[~complete, :] = np.nan
    values[:, ~metric_complete] = np.nan
    values[denominator == 0] = np.nan
    return values, reasons


def _selection_pair(first, second):
    """Paired Spearman with missing and constant vectors reported separately."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.ndim == 1:
        first = first[None, :]
    if second.ndim == 1:
        second = np.broadcast_to(second, first.shape)
    values, constant_first, constant_second = _replica_rho(np.nan_to_num(first), np.nan_to_num(second))
    complete = np.isfinite(first).all(axis=1) & np.isfinite(second).all(axis=1)
    reasons = ["MISSING_MODEL_OR_COORDINATE" if not complete[i] else
               "CONSTANT_FIRST_VECTOR" if constant_first[i] else
               "CONSTANT_SECOND_VECTOR" if constant_second[i] else None for i in range(len(first))]
    values[np.asarray([reason is not None for reason in reasons])] = np.nan
    return {"values": values, "reasons": reasons, "summary": _sufficiency_summary(values)}


def _selection_encode_rho(values):
    values = np.asarray(values, dtype="<f8")
    raw = values.tobytes(order="C")
    return {"encoding": "zlib-base64-little-endian-float64", "shape": list(values.shape),
            "sha256": sha256(raw).hexdigest(), "data": b64encode(zlib.compress(raw)).decode("ascii")}


def selection_decode_rho(payload):
    """Decode retained numerical draws with exact byte provenance and shape."""
    if (payload.get("encoding") != "zlib-base64-little-endian-float64"
            or payload.get("shape") != [D287_ATTEMPTS, len(D283_METRIC_IDS)]):
        raise ValueError("D287 retained rho encoding or shape differs")
    raw = zlib.decompress(b64decode(payload["data"], validate=True))
    if len(raw) != D287_ATTEMPTS * len(D283_METRIC_IDS) * 8 or sha256(raw).hexdigest() != payload["sha256"]:
        raise ValueError("D287 retained rho checksum differs")
    return np.frombuffer(raw, dtype="<f8").reshape(payload["shape"])


def _selection_agreement_summary(agreement):
    return {"summary": agreement["summary"], "reason_counts": dict(Counter(reason for reason in agreement["reasons"] if reason))}


def _selection_cost(costs, selected):
    result = {}
    for name, raw in sorted(costs.items()):
        values = np.asarray(raw, dtype=float)[selected]
        known = np.isfinite(values)
        result[name] = {"known_document_count": known.sum(axis=1),
                        "unknown_document_count": (~known).sum(axis=1),
                        "known_sum": np.where(known, values, 0).sum(axis=1),
                        "total": np.where(known.all(axis=1), values.sum(axis=1), np.nan)}
    return result


def analyze_chain_selection_reference_dataset(
    dataset_id, *, model_ids, metric_values, document_ids, llm_sums, llm_counts,
    proposal_chain_counts, permutations, sample_sizes=None, llm_pre_model_chain_counts=None,
    wave_ids=None, class_ids=None, class_roster=None, class_chain_lengths=None, document_lengths=None, costs=None, references=None, cost_metadata=None,
):
    """D287 proposal prefixes and threshold-2 matched saved references, without inference.

    Saved document reductions use [model, document] axes. The retained D284
    permutations are inputs; this function never generates a random stream.
    """
    n = len(document_ids)
    metrics = np.asarray(metric_values, dtype=float)
    permutations = np.asarray(permutations)
    if (len(model_ids) != 24 or len(set(model_ids)) != 24 or metrics.shape != (24, 29)
            or not n or len(set(document_ids)) != n or permutations.shape != (D287_ATTEMPTS, n)
            or permutations.dtype.kind not in "iu"
            or not np.all(np.sort(permutations, axis=1) == np.arange(n))):
        raise ValueError("D287 requires 24 models, 29 coordinates and 1000 retained permutations")
    if set(llm_sums) != set(D287_THRESHOLDS) or set(llm_counts) != set(D287_THRESHOLDS):
        raise ValueError("D287 requires all five thresholds")
    sums, counts = {}, {}
    for threshold in D287_THRESHOLDS:
        sums[threshold] = np.asarray(llm_sums[threshold], dtype=float).T
        counts[threshold] = np.asarray(llm_counts[threshold], dtype=float).T
        a, b = sums[threshold], counts[threshold]
        if (a.shape != (n, 24) or b.shape != a.shape or not np.isfinite(a).all()
                or not np.isfinite(b).all() or np.any(b < 0) or np.any(b != np.floor(b))
                or np.any((b == 0) & (a != 0))):
            raise ValueError("D287 saved LLM reductions differ")
    masks = {}
    for name, raw in sorted(proposal_chain_counts.items()):
        values = np.asarray(raw)
        if values.shape != (n,) or values.dtype.kind not in "iu" or np.any(values < 0):
            raise ValueError("D287 original proposal counts differ")
        masks[name] = values >= 2
    if not masks or "union" in masks:
        raise ValueError("D287 requires original methods; union is derived")
    masks["union"] = np.logical_or.reduce(list(masks.values()))
    grid = list(sample_sizes) if sample_sizes is not None else [1, 2, 5, 10, *range(20, n + 1, 10)]
    if any(type(size) is not int or not 0 < size <= n for size in grid):
        raise ValueError("D287 subset grid differs")
    grid = sorted(set(grid))
    waves = np.asarray(wave_ids if wave_ids is not None else ["full"] * n)
    if waves.shape != (n,):
        raise ValueError("D287 wave roster differs")
    costs = {} if costs is None else costs
    if any(np.asarray(raw).shape != (n,) or np.any(np.asarray(raw, dtype=float) < 0) for raw in costs.values()):
        raise ValueError("D287 document cost roster differs")
    labels = [tuple(row) for row in class_ids] if class_ids is not None else [()] * n
    if len(labels) != n:
        raise ValueError("D287 class roster differs")
    roster = tuple(class_roster) if class_roster is not None else tuple(sorted({label for row in labels for label in row}))
    if len(set(roster)) != len(roster) or any(set(row) - set(roster) for row in labels):
        raise ValueError("D287 class labels differ")
    class_lengths = class_chain_lengths if class_chain_lengths is not None else [{} for _ in range(n)]
    if (len(class_lengths) != n or any(set(row) - set(roster) for row in class_lengths)
            or any(type(length) is not int or length < 1 for row in class_lengths for lengths in row.values() for length in lengths)):
        raise ValueError("D287 class chain lengths differ")
    lengths = np.asarray(document_lengths if document_lengths is not None else [np.nan] * n, dtype=float)
    if lengths.shape != (n,) or np.any(lengths < 0):
        raise ValueError("D287 document length roster differs")
    llm_pre = {}
    if llm_pre_model_chain_counts is not None:
        if set(llm_pre_model_chain_counts) != set(D287_THRESHOLDS):
            raise ValueError("D287 pre-model LLM thresholds differ")
        for threshold, raw in llm_pre_model_chain_counts.items():
            raw = np.asarray(raw)
            if raw.shape != (n,) or raw.dtype.kind not in "iu" or np.any(raw < 0):
                raise ValueError("D287 pre-model LLM counts differ")
            llm_pre[threshold] = raw >= 2
    descriptive = []
    for threshold in D287_THRESHOLDS:
        usable = counts[threshold] > 0
        for wave in ["full", *[name for name in dict.fromkeys(waves.tolist()) if name != "full"]]:
            wave_mask = np.ones(n, dtype=bool) if wave == "full" else waves == wave
            for name, mask in masks.items():
                selected = mask & wave_mask
                truth = llm_pre.get(threshold)
                confusion = None if truth is None else {
                    "true_positive": int((selected & truth).sum()),
                    "false_positive": int((selected & ~truth).sum()),
                    "false_negative": int((~mask & wave_mask & truth).sum()),
                    "true_negative": int((~mask & wave_mask & ~truth).sum())}
                support = [{"class_id": label, "eligible_document_count": sum(bool(wave_mask[i]) and label in row for i, row in enumerate(labels)),
                            "proposal_document_count": sum(bool(selected[i]) and label in row for i, row in enumerate(labels))} for label in roster]
                for item in support:
                    label = item["class_id"]
                    eligible_chains = [[length for length in row.get(label, ()) if length >= threshold] for row in class_lengths]
                    item["chain_count"] = sum(len(lengths) for i, lengths in enumerate(eligible_chains) if wave_mask[i])
                    item["selected_chain_count"] = sum(len(lengths) for i, lengths in enumerate(eligible_chains) if selected[i])
                    item["unselected_document_count"] = sum(bool(wave_mask[i] and not mask[i]) and label in row for i, row in enumerate(labels))
                    item["threshold_document_count"] = sum(bool(wave_mask[i]) and bool(lengths) for i, lengths in enumerate(eligible_chains))
                    item["selected_threshold_document_count"] = sum(bool(selected[i]) and bool(lengths) for i, lengths in enumerate(eligible_chains))
                    sole, shared = [], []
                    for i, row in enumerate(class_lengths):
                        maxima = {key: max(lengths) for key, lengths in row.items() if lengths and max(lengths) >= threshold}
                        winners = [key for key, length in maxima.items() if length == max(maxima.values())] if maxima else []
                        sole.append(label in winners and len(winners) == 1)
                        shared.append(label in winners and len(winners) > 1)
                    item["sole_document_maximum_count"] = sum(bool(wave_mask[i]) and flag for i, flag in enumerate(sole))
                    item["shared_document_maximum_count"] = sum(bool(wave_mask[i]) and flag for i, flag in enumerate(shared))
                    item["selected_sole_document_maximum_count"] = sum(bool(selected[i]) and flag for i, flag in enumerate(sole))
                    item["selected_shared_document_maximum_count"] = sum(bool(selected[i]) and flag for i, flag in enumerate(shared))
                maxima = [row["proposal_document_count"] for row in support]
                descriptive.append({"threshold": threshold, "wave_id": wave, "method_id": name,
                    "document_count": int(wave_mask.sum()), "proposal_count": int(selected.sum()),
                    "proposal_fraction": float(selected.sum() / wave_mask.sum()) if wave_mask.any() else None,
                    "llm_positive_count": int((truth & wave_mask).sum()) if truth is not None else None,
                    "confusion": confusion, "usable_document_counts": usable[selected].sum(axis=0),
                    "all_model_usable_document_count": int((usable.all(axis=1) & selected).sum()),
                    "class_support": support, "class_proposal_maximum": max(maxima) if maxima else None,
                    "classes_without_proposals": sum(value == 0 for value in maxima),
                    "baseline_usable_document_counts": usable[wave_mask].sum(axis=0),
                    "baseline_all_model_usable_document_count": int((usable.all(axis=1) & wave_mask).sum()),
                    "document_length_summary": {"full": _sufficiency_summary(lengths[wave_mask]),
                        "selected": _sufficiency_summary(lengths[selected]),
                        "unselected": _sufficiency_summary(lengths[wave_mask & ~mask])},
                    "chain_length_summary": {policy: _sufficiency_summary(np.asarray([
                        length for i, row in enumerate(class_lengths) if keep[i] for values in row.values()
                        for length in values if length >= threshold], dtype=float))
                        for policy, keep in (("full", wave_mask), ("selected", selected), ("unselected", wave_mask & ~mask))},
                    "baseline_cost": _selection_cost(costs, np.flatnonzero(wave_mask)[None, :]),
                    "unselected_cost": _selection_cost(costs, np.flatnonzero(wave_mask & ~mask)[None, :]),
                    "cost": _selection_cost(costs, np.flatnonzero(selected)[None, :])})
    blocks = []
    for threshold in D287_THRESHOLDS:
        numerator, denominator = sums[threshold], counts[threshold]
        full_scores, full_sums, full_counts = _selection_scores(numerator, denominator, np.arange(n)[None, :])
        full_rho, full_reasons = _selection_correlations(full_scores, metrics)
        methods = []
        for name, mask in masks.items():
            maximum = int(mask.sum())
            filtered = np.asarray([row[mask[row]] for row in permutations], dtype=np.int64)
            sizes = sorted({size for size in grid if size <= maximum} | ({maximum} if maximum else set()))
            subsets = []
            for size in sizes:
                comparisons = {}
                for policy, selected in (("proposal", filtered[:, :size]), ("random", permutations[:, :size])):
                    score, selected_sums, selected_counts = _selection_scores(numerator, denominator, selected)
                    rho, reasons = _selection_correlations(score, metrics)
                    summary = _sufficiency_summary(rho, full_rho[0])
                    summary.pop("absolute_error_replicas", None)
                    comparisons[policy] = {"scores": score, "sums": selected_sums, "chain_counts": selected_counts,
                        "rho": rho, "reasons": reasons, "summary": summary,
                        "model_rank_agreement": _selection_pair(score, full_scores[0]),
                        "metric_rank_agreement": _selection_pair(rho, full_rho[0]),
                        "usable_document_counts": (denominator[selected] > 0).sum(axis=1),
                        "all_model_usable_document_counts": (denominator[selected] > 0).all(axis=2).sum(axis=1),
                        "cost": _selection_cost(costs, selected)}
                delta = comparisons["proposal"]["rho"] - comparisons["random"]["rho"]
                subsets.append({"n": size, "terminal_proposal_count": size == maximum,
                    "proposal": comparisons["proposal"], "random": comparisons["random"],
                    "rho_difference_summary": _sufficiency_summary(delta),
                    "paired_model_rank_agreement": _selection_pair(comparisons["proposal"]["scores"], comparisons["random"]["scores"]),
                    "paired_metric_rank_agreement": _selection_pair(comparisons["proposal"]["rho"], comparisons["random"]["rho"])})
                for comparison in comparisons.values():
                    raw_rho = comparison.pop("rho")
                    if size <= 100:
                        comparison["rho_draws"] = _selection_encode_rho(raw_rho)
                    for field in ("scores", "sums", "chain_counts", "usable_document_counts", "all_model_usable_document_counts"):
                        comparison[field + "_summary"] = _sufficiency_summary(comparison.pop(field))
                    comparison["reason_counts"] = dict(Counter(reason for row in comparison.pop("reasons") for reason in row if reason))
                    for field in ("model_rank_agreement", "metric_rank_agreement"):
                        comparison[field] = _selection_agreement_summary(comparison[field])
                    for fields in comparison["cost"].values():
                        for field, values in list(fields.items()):
                            fields[field] = _sufficiency_summary(values)
                for field in ("paired_model_rank_agreement", "paired_metric_rank_agreement"):
                    subsets[-1][field] = _selection_agreement_summary(subsets[-1][field])
            methods.append({"method_id": name, "proposal_count": maximum, "subsets": subsets})
        blocks.append({"threshold": threshold, "full_scores": full_scores[0], "full_sums": full_sums[0],
                       "full_chain_counts": full_counts[0], "full_rho": full_rho[0], "full_reasons": full_reasons[0], "methods": methods})
    saved = {"llm": {"sums": sums[2], "counts": counts[2]}}
    for name, reduction in sorted((references or {}).items()):
        if name == "llm":
            raise ValueError("D287 LLM reference is supplied by threshold 2")
        a, b = np.asarray(reduction["sums"], dtype=float).T, np.asarray(reduction["counts"], dtype=float).T
        if (a.shape != (n, 24) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all()
                or np.any(b < 0) or np.any(b != np.floor(b)) or np.any((b == 0) & (a != 0))):
            raise ValueError("D287 saved reference reductions differ")
        saved[name] = {"sums": a, "counts": b}
    matched = []
    reference_blocks = [("seven", ("llm", "tfidf"))]
    label_names = tuple(name for name in saved if name not in ("llm", "tfidf"))
    if label_names:
        if len(label_names) != 2:
            raise ValueError("D287 label reference block requires global and per-label")
        reference_blocks.append(("five", ("llm", "tfidf", *label_names)))
    for block_id, names in reference_blocks:
        if any(name not in saved for name in names):
            continue
        common = np.logical_and.reduce([saved[name]["counts"].all(axis=1) for name in names])
        for support_id, selected in (("nominal", np.arange(n)), ("all_reference_all_model_intersection", np.flatnonzero(common))):
            scores, rhos, reasons, reductions = [], [], [], []
            for name in names:
                score, a, b = _selection_scores(saved[name]["sums"], saved[name]["counts"], selected[None, :])
                rho, why = _selection_correlations(score, metrics)
                scores.append(score[0]); rhos.append(rho[0]); reasons.append(why[0])
                reductions.append({"reference_id": name, "sums": a[0], "counts": b[0], "scores": score[0],
                    "usable_document_counts": (saved[name]["counts"][selected] > 0).sum(axis=0),
                    "usable_document_mask": (saved[name]["counts"][selected] > 0).tolist()})
            pairs = []
            matrix = np.full((len(names), len(names)), np.nan)
            for i, first in enumerate(names):
                for j, second in enumerate(names):
                    agreement = _selection_pair(scores[i], scores[j])
                    matrix[i, j] = agreement["values"][0]
                    if i < j:
                        pairs.append({"first_reference_id": first, "second_reference_id": second,
                                      "rho_difference": rhos[i] - rhos[j], "model_rank_reason": agreement["reasons"][0]})
            matched.append({"block_id": block_id, "support_id": support_id, "threshold": 2,
                "reference_ids": names, "document_count": len(selected), "nominal_document_count": n,
                "all_reference_all_model_intersection_count": int(common.sum()), "intersection_lost_document_count": int(n - common.sum()),
                "document_ids": [document_ids[i] for i in selected],
                "reductions": reductions, "rho": rhos, "reasons": reasons,
                "model_rank_matrix": matrix, "pairs": pairs})
    return _sufficiency_json({"schema": "intracoh-chain-selection-reference-d287-1", "dataset_id": dataset_id,
        "metric_ids": D283_METRIC_IDS, "model_ids": model_ids, "document_ids": document_ids,
        "attempts": D287_ATTEMPTS, "permutation_sha256": sha256(permutations.astype("<i8").tobytes()).hexdigest(),
        "proposal_masks": masks, "descriptive": descriptive, "selection": blocks, "matched_references": matched,
        "formal": False, "cost_metadata": cost_metadata or {}, "global_scope_shared_not_additive": True,
        "cost_policy": "unknown totals remain unavailable; known partial sums are explicit"})


def analyze_chain_selection_reference_cross(
    dataset_results, *, required_dataset_ids=D250_ANALYSIS_CONTEXT.primary_dataset_ids,
    label_dataset_ids=D255_ANALYSIS_CONTEXT.primary_dataset_ids,
):
    """Equal-corpus descriptive means require all seven or all five components."""
    required, labels = tuple(required_dataset_ids), tuple(label_dataset_ids)
    if len(required) != 7 or tuple(row["dataset_id"] for row in dataset_results) != required:
        raise ValueError("D287 cross requires the exact seven-corpus roster")
    if len(labels) != 5 or not set(labels) <= set(required):
        raise ValueError("D287 label comparison requires five declared corpora")
    if any(tuple(row["metric_ids"]) != D283_METRIC_IDS or row["attempts"] != D287_ATTEMPTS for row in dataset_results):
        raise ValueError("D287 cross axes differ")
    selection = []
    for index, first in enumerate(dataset_results[0]["selection"]):
        components = [row["selection"][index] for row in dataset_results]
        if any(row["threshold"] != first["threshold"] for row in components):
            raise ValueError("D287 threshold order differs")
        methods = []
        for method in first["methods"]:
            matches = [next((item for item in row["methods"] if item["method_id"] == method["method_id"]), None) for row in components]
            if any(row is None for row in matches):
                raise ValueError("D287 proposal method roster differs")
            sizes = sorted(size for size in set.intersection(*[{item["n"] for item in row["subsets"]} for row in matches]) if size <= 100)
            subsets = []
            for size in sizes:
                draws = [next(item for item in row["subsets"] if item["n"] == size) for row in matches]
                item = {"n": size}
                for policy in ("proposal", "random"):
                    mean = np.mean(np.asarray([selection_decode_rho(draw[policy]["rho_draws"]) for draw in draws], dtype=float), axis=0)
                    full = np.mean(np.asarray([row["full_rho"] for row in components], dtype=float), axis=0)
                    summary = _sufficiency_summary(mean, full)
                    summary.pop("absolute_error_replicas", None)
                    item[policy] = {"rho_draws": _selection_encode_rho(mean), "summary": summary,
                                    "metric_rank_agreement": _selection_agreement_summary(_selection_pair(mean, full))}
                delta = selection_decode_rho(item["proposal"]["rho_draws"]) - selection_decode_rho(item["random"]["rho_draws"])
                item.update({"rho_difference_summary": _sufficiency_summary(delta)})
                subsets.append(item)
            methods.append({"method_id": method["method_id"], "subsets": subsets})
        selection.append({"threshold": first["threshold"], "full_rho": np.mean(np.asarray([row["full_rho"] for row in components], dtype=float), axis=0), "methods": methods})
    matched = []
    by_dataset = {row["dataset_id"]: row for row in dataset_results}
    for block_id, ids in (("seven", required), ("five", labels)):
        for support_id in ("nominal", "all_reference_all_model_intersection"):
            rows = [next((item for item in by_dataset[dataset]["matched_references"]
                          if item["block_id"] == block_id and item["support_id"] == support_id), None) for dataset in ids]
            if any(row is None for row in rows):
                matched.append({"block_id": block_id, "support_id": support_id, "dataset_ids": ids,
                                "status": UNAVAILABLE, "reason": "MISSING_REQUIRED_CORPUS_REFERENCE_BLOCK"})
                continue
            first = rows[0]
            if any(row["reference_ids"] != first["reference_ids"] for row in rows):
                raise ValueError("D287 matched reference axes differ")
            matched.append({"block_id": block_id, "support_id": support_id, "dataset_ids": ids,
                "reference_ids": first["reference_ids"], "rho": np.mean(np.asarray([row["rho"] for row in rows], dtype=float), axis=0),
                "model_rank_matrix": np.mean(np.asarray([row["model_rank_matrix"] for row in rows], dtype=float), axis=0),
                "pairs": [{"first_reference_id": pair["first_reference_id"], "second_reference_id": pair["second_reference_id"],
                           "rho_difference": np.mean(np.asarray([row["pairs"][i]["rho_difference"] for row in rows], dtype=float), axis=0)}
                          for i, pair in enumerate(first["pairs"])]})
    shared_costs = {}
    for row in dataset_results:
        metadata = row.get("cost_metadata", {})
        shared_costs[canonical_json_bytes(metadata)] = metadata
    return _sufficiency_json({"schema": "intracoh-chain-selection-reference-cross-d287-1", "dataset_ids": required,
        "shared_global_cost_metadata": list(shared_costs.values()), "global_scope_shared_not_additive": True,
        "label_dataset_ids": labels, "metric_ids": D283_METRIC_IDS, "attempts": D287_ATTEMPTS,
        "selection": selection, "matched_references": matched, "formal": False,
        "missing_policy": "any missing model, coordinate or corpus makes that result unavailable"})
