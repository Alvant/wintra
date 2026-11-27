"""Fit-only weighted intratext coherence with fail-closed identity binding."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence, Set
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import heapq
import math
from pathlib import Path
import tempfile

import numpy as np

from .reference_chains import parse_vw_documents


PAIR_STATISTICS_SCHEMA = "intracoh-weighted-pair-statistics-1"
VALID = "VALID"
INVALID = "INVALID"
STRUCTURAL_MISSING = "STRUCTURAL_MISSING"
MAX_DISTANCE = 10
_PAIR_CHUNK_SIZE = 65_536
_PAIR_BUILD_CHUNK_SIZE = 1_000_000
_PAIR_MERGE_FAN_IN = 16
_PAIR_ROW_DTYPE = np.dtype([("left", "<u8"), ("right", "<u8"), ("count", "<u8")])
_RELEVANCE_VARIANTS = ("posterior", "phi")
_ASSOCIATIONS = ("pmi", "ppmi", "npmi")
CV_SCHEMA = "intracoh-roder-cv-1"
CV_WINDOW_SIZE = 110
CV_PROFILES = (10, 20, 50, 100)
_CV_EPSILON = 1e-12
STANDARD_COHERENCE_SCHEMA = "intracoh-standard-coherence-1"
STANDARD_WINDOW_SIZE = 10
STANDARD_PROFILES = (10, 20, 50, 100)
_STANDARD_METRICS = ("uci_pmi", "npmi", "umass")
LEGACY_COHERENCE_SCHEMA = "intracoh-legacy-coherence-1"
_LEGACY_TOPIC_METRICS = (
    "semantic_l2",
    "semantic_cos",
    "semantic_var",
    "published_toplen",
    "topicnet_segment_toplen",
)


@dataclass(frozen=True, slots=True)
class WeightedPairStatistics:
    """Immutable sparse sufficient statistics and canonical fit-corpus identity."""

    schema_version: str
    main_modality: str
    document_ids: tuple[str, ...]
    corpus_sha256: str
    dictionary_sha256: str
    identity_sha256: str
    directed_pair_counts: tuple[tuple[int, int, int], ...] | np.ndarray
    marginal_counts: tuple[int, ...]
    total_directed_pairs: int
    _scratch: tempfile.TemporaryDirectory[str] | None = None
    _scratch_peak_bytes: int = 0

    def directed_pair_counts_array(self) -> np.ndarray:
        """Return sorted little-endian triples without copying compact statistics."""

        if isinstance(self.directed_pair_counts, np.ndarray):
            return self.directed_pair_counts
        result = np.asarray(self.directed_pair_counts, dtype="<u8").reshape((-1, 3))
        result.flags.writeable = False
        return result


@dataclass(frozen=True, slots=True)
class WeightedCoherenceObservation:
    """One long-form topic, relevance, and association observation."""

    topic_id: str
    topic_role: str
    relevance: str
    association: str
    scientific_role: str
    direction: str
    status: str
    reason: str | None
    value: float | None
    positive_weight_occurrence_pair_count: int
    unordered_distinct_type_pair_count: int
    effective_sample_size: float | None


@dataclass(frozen=True, slots=True)
class WeightedCoherenceResult:
    """Complete weighted-coherence result or one trajectory-level invalidity."""

    status: str
    reason: str | None
    observations: tuple[WeightedCoherenceObservation, ...]


@dataclass(frozen=True, slots=True)
class LegacyCoherenceObservation:
    """One topic-level legacy score or the model-level FoCon score."""

    level: str
    topic_id: str | None
    topic_role: str | None
    metric: str
    scientific_role: str
    direction: str
    status: str
    reason: str | None
    value: float | None
    support_count: int


@dataclass(frozen=True, slots=True)
class LegacyCoherenceResult:
    """Complete D-117 legacy block or one trajectory-level invalidity."""

    schema_version: str
    status: str
    reason: str | None
    observations: tuple[LegacyCoherenceObservation, ...]


@dataclass(frozen=True, slots=True)
class CvCoherenceAudit:
    """Population facts needed to audit exact boolean-window estimation."""

    window_size: int
    fit_document_count: int
    short_document_count: int
    virtual_document_count: int
    sliding_window_count: int
    probability_denominator: int
    segment_count: int
    relevant_vocabulary_size: int


@dataclass(frozen=True, slots=True)
class CvCoherenceObservation:
    """One exact Röder C_v topic/profile observation."""

    topic_id: str
    topic_role: str
    profile_size: int
    scientific_role: str
    direction: str
    status: str
    reason: str | None
    value: float | None


@dataclass(frozen=True, slots=True)
class CvCoherenceResult:
    """Exact C_v observations and their boolean-window audit population."""

    schema_version: str
    status: str
    reason: str | None
    observations: tuple[CvCoherenceObservation, ...]
    audit: CvCoherenceAudit


@dataclass(frozen=True, slots=True)
class StandardCoherenceAudit:
    """Population facts for UCI/Newman PMI, NPMI, and UMass."""

    window_size: int
    fit_document_count: int
    eligible_document_count: int
    short_document_count: int
    eligible_occurrence_pair_count: int
    probability_denominator: int
    relevant_vocabulary_size: int


@dataclass(frozen=True, slots=True)
class StandardCoherenceObservation:
    """One standard-coherence topic/profile/metric observation."""

    topic_id: str
    topic_role: str
    profile_size: int
    metric: str
    scientific_role: str
    direction: str
    status: str
    reason: str | None
    value: float | None
    support_count: int


@dataclass(frozen=True, slots=True)
class StandardCoherenceResult:
    """Standard-coherence observations and their fit-only audit population."""

    schema_version: str
    status: str
    reason: str | None
    observations: tuple[StandardCoherenceObservation, ...]
    audit: StandardCoherenceAudit


def _topic_layout(phi_topic_ids, specific_topic_ids, background_topic_ids, topic_order):
    specific = _identifiers(specific_topic_ids, "specific_topic_ids")
    background = _identifiers(background_topic_ids, "background_topic_ids", allow_empty=True)
    if set(specific).intersection(background):
        raise ValueError("specific and background topic IDs must be disjoint")
    topics = specific + background if topic_order is None else _identifiers(topic_order, "topic_order")
    if set(topics) != set(specific + background) or _identifiers(phi_topic_ids, "phi_topic_ids") != topics:
        raise ValueError("Phi topic identity differs from configured topics")
    return topics, frozenset(specific)


def _check_inference_metadata(num_passes, reuse_theta):
    """Check historical fit-run metadata when supplied by experiment callers."""
    if num_passes is None and reuse_theta is None:
        return
    if type(num_passes) is not int or num_passes != 10:
        raise ValueError("Theta_fit num_document_passes must be exactly 10")
    if reuse_theta is not False:
        raise ValueError("Theta_fit reuse_theta must be false")


def build_weighted_pair_statistics(
    vw_lines: Sequence[str] | Path,
    dictionary_identity: Sequence[tuple[str, str]],
    *,
    main_modality: str,
    scratch_dir: str | Path | None = None,
    scratch_report: list[int] | None = None,
) -> WeightedPairStatistics:
    """Build D-116 sparse directed pair counts from canonical fit VW lines."""

    identity = _dictionary_identity(dictionary_identity, main_modality)
    _main_modality(main_modality)
    if isinstance(vw_lines, Path):
        with vw_lines.open(encoding="utf-8") as source:
            document_count = sum(1 for _ in source)
        lines = vw_lines.open(encoding="utf-8")
    else:
        document_count = _fit_line_count(vw_lines)
        lines = iter(vw_lines)
    if not document_count:
        raise ValueError("fit documents must not be empty")
    token_rows = {token: index for index, (_, token) in enumerate(identity)}
    if len(identity) >= 2**32:
        raise ValueError("dictionary exceeds compact pair key capacity")
    corpus_digest = _new_corpus_digest(main_modality, document_count)
    document_ids_list: list[str] = []
    seen_ids: set[str] = set()
    marginals_array = np.zeros(len(identity), dtype="<u8")
    total = 0
    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    scratch = tempfile.TemporaryDirectory(prefix="weighted-pairs-", dir=scratch_dir)
    pending: list[np.ndarray] = []
    pending_size = 0
    runs: list[Path] = []
    try:
        try:
            for raw_line in lines:
                document_id, tokens = _fit_document(raw_line, main_modality)
                if document_id in seen_ids:
                    raise ValueError("VW document identifiers must be unique")
                seen_ids.add(document_id)
                document_ids_list.append(document_id)
                _update_corpus_digest(corpus_digest, document_id, tokens)
                left, right = _document_pair_rows(tokens, token_rows)
                total += 2 * len(left)
                np.add.at(marginals_array, left, 1)
                np.add.at(marginals_array, right, 1)
                for first, second in ((left, right), (right, left)):
                    for start in range(0, len(first), _PAIR_BUILD_CHUNK_SIZE):
                        stop = start + _PAIR_BUILD_CHUNK_SIZE
                        keys = (first[start:stop].astype("<u8") << 32) | second[
                            start:stop
                        ].astype("<u8")
                        pending.append(keys)
                        pending_size += len(keys)
                        if pending_size >= _PAIR_BUILD_CHUNK_SIZE:
                            runs.append(
                                _write_pair_run(Path(scratch.name), len(runs), pending)
                            )
                            pending.clear()
                            pending_size = 0
        finally:
            if isinstance(vw_lines, Path):
                lines.close()
        if len(document_ids_list) != document_count:
            raise ValueError("fit document count changed during reading")
        if pending:
            runs.append(_write_pair_run(Path(scratch.name), len(runs), pending))
        directed_pair_counts, scratch_peak_bytes = _merge_pair_runs(Path(scratch.name), runs)
    except BaseException:
        if scratch_report is not None:
            scratch_report[0] = max(
                scratch_report[0],
                sum(path.stat().st_size for path in Path(scratch.name).rglob("*") if path.is_file()),
            )
        scratch.cleanup()
        raise
    if scratch_report is not None:
        scratch_report[0] = max(scratch_report[0], scratch_peak_bytes)
    document_ids = tuple(document_ids_list)
    corpus_sha256 = corpus_digest.hexdigest()
    dictionary_sha256 = _dictionary_identity_sha256(main_modality, identity)
    marginal_counts = tuple(int(value) for value in marginals_array)
    identity_sha256 = _statistics_identity(
        main_modality,
        document_ids,
        corpus_sha256,
        dictionary_sha256,
        directed_pair_counts,
        marginal_counts,
        total,
    )
    return WeightedPairStatistics(
        schema_version=PAIR_STATISTICS_SCHEMA,
        main_modality=main_modality,
        document_ids=document_ids,
        corpus_sha256=corpus_sha256,
        dictionary_sha256=dictionary_sha256,
        identity_sha256=identity_sha256,
        directed_pair_counts=directed_pair_counts,
        marginal_counts=marginal_counts,
        total_directed_pairs=total,
        _scratch=scratch if isinstance(directed_pair_counts, np.ndarray) else None,
        _scratch_peak_bytes=scratch_peak_bytes,
    )


def score_weighted_coherence(
    statistics: WeightedPairStatistics,
    *,
    fit_vw_lines: Sequence[str],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_fit: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    background_topic_ids: Sequence[str] = (),
    topic_order: Sequence[str] | None = None,
    theta_num_document_passes: int | None = None,
    theta_reuse_theta: bool | None = None,
    scratch_dir: str | Path | None = None,
    scratch_report: list[int] | None = None,
) -> WeightedCoherenceResult:
    """Score exact specific topics and optional background from final Phi/Theta."""

    pair_counts = _validated_statistics(statistics)
    topics, specific = _topic_layout(
        phi_topic_ids, specific_topic_ids, background_topic_ids, topic_order
    )
    if _identifiers(theta_topic_ids, "theta_topic_ids") != topics:
        raise ValueError("Theta topic identity differs from configured topics")
    identity = _dictionary_identity(
        phi_dictionary_identity, statistics.main_modality
    )
    if (
        _dictionary_identity_sha256(statistics.main_modality, identity)
        != statistics.dictionary_sha256
    ):
        raise ValueError("Phi dictionary identity differs from pair statistics")
    if (
        _identifiers(theta_document_ids, "theta_document_ids")
        != statistics.document_ids
    ):
        raise ValueError("Theta document identity differs from fit documents")
    _check_inference_metadata(theta_num_document_passes, theta_reuse_theta)

    token_rows = {token: index for index, (_, token) in enumerate(identity)}
    phi_values = _matrix(phi, (len(token_rows), len(topics)), "Phi")
    _probability_columns(phi_values, "Phi")
    theta_values = None
    if theta_fit is not None:
        theta_values = _matrix(
            theta_fit, (len(topics), len(statistics.document_ids)), "Theta_fit"
        )
        _probability_columns(theta_values, "Theta_fit")
    shape = (len(_RELEVANCE_VARIANTS), len(topics))
    denominators = np.zeros(shape, dtype=np.float64)
    squared_weights = np.zeros(shape, dtype=np.float64)
    positive_counts = np.zeros(shape, dtype=np.int64)
    numerators = np.zeros(shape + (len(_ASSOCIATIONS),), dtype=np.float64)
    distinct_counts = np.zeros(shape, dtype=np.int64)
    for left_row, right_row, _ in pair_counts:
        if left_row < right_row:
            distinct_counts[1] += (
                (phi_values[left_row] > 0.0)
                & (phi_values[right_row] > 0.0)
            )
    pair_index = (
        pair_counts.view(_PAIR_ROW_DTYPE).reshape(-1)
        if isinstance(pair_counts, np.ndarray)
        else np.asarray(
            [(left, right, 0) for left, right, _ in pair_counts],
            dtype=_PAIR_ROW_DTYPE,
        )
    )
    line_count = _fit_line_count(fit_vw_lines)
    if line_count != len(statistics.document_ids):
        raise ValueError("fit corpus identity differs from pair statistics")
    corpus_digest = _new_corpus_digest(statistics.main_modality, line_count)
    invalid_mixture = False

    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="weighted-topics-", dir=scratch_dir) as mask_dir:
        posterior_pair_topics = np.memmap(
            Path(mask_dir) / "topic-masks.u4",
            dtype=np.uint8, mode="w+",
            shape=(max(1, len(pair_counts)), 4 * ((len(topics) + 31) // 32)),
        )
        if scratch_report is not None:
            scratch_report[0] = max(
                scratch_report[0],
                (Path(mask_dir) / "topic-masks.u4").stat().st_size,
            )
        posterior_pair_topics.fill(0)
        for document_index, raw_line in enumerate(fit_vw_lines):
            document_id, tokens = _fit_document(raw_line, statistics.main_modality)
            if document_id != statistics.document_ids[document_index]:
                raise ValueError("fit corpus identity differs from pair statistics")
            _update_corpus_digest(corpus_digest, document_id, tokens)
            left, right = _document_pair_rows(tokens, token_rows)
            if left.size == 0:
                continue
            endpoint_rows = np.unique(np.concatenate((left, right)))
            posterior = None
            if theta_values is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    endpoint_weights = (
                        phi_values[endpoint_rows] * theta_values[:, document_index]
                    )
                    mixtures = endpoint_weights.sum(axis=1, dtype=np.float64)
                if np.any(~np.isfinite(mixtures)) or np.any(mixtures <= 0.0):
                    invalid_mixture = True
                    continue
                posterior = endpoint_weights / mixtures[:, None]

            distinct = left != right
            if not np.any(distinct):
                continue
            unordered = np.sort(np.column_stack((left[distinct], right[distinct])), axis=1)
            pair_rows, multiplicities = np.unique(
                unordered, axis=0, return_counts=True
            )
            left_rows, right_rows = pair_rows[:, 0], pair_rows[:, 1]
            left_offsets = np.searchsorted(endpoint_rows, left_rows)
            right_offsets = np.searchsorted(endpoint_rows, right_rows)
            query = np.empty(len(pair_rows), dtype=_PAIR_ROW_DTYPE)
            query["left"] = left_rows
            query["right"] = right_rows
            query["count"] = 0
            positions = np.searchsorted(pair_index, query)
            if np.any(positions == len(pair_counts)):
                raise ValueError("fit pair differs from pair statistics")
            if np.any(pair_index[positions]["left"] != left_rows) or np.any(
                pair_index[positions]["right"] != right_rows
            ):
                raise ValueError("fit pair differs from pair statistics")
            matched_counts = (
                pair_counts[positions, 2]
                if isinstance(pair_counts, np.ndarray)
                else [pair_counts[int(index)][2] for index in positions]
            )
            association_values = np.asarray(
                [
                    _association_value(
                        statistics,
                        int(left_row),
                        int(right_row),
                        int(count),
                    )
                    for (left_row, right_row), count in zip(
                        pair_rows, matched_counts, strict=True
                    )
                ],
                dtype=np.float64,
            )
            phi_weights = np.sqrt(phi_values[left_rows]) * np.sqrt(phi_values[right_rows])
            relevance_values = [(1, phi_weights)]
            if posterior is not None:
                posterior_weights = np.sqrt(posterior[left_offsets]) * np.sqrt(posterior[right_offsets])
                relevance_values.append((0, posterior_weights))
            occurrence_counts = multiplicities[:, None]
            with np.errstate(over="ignore", invalid="ignore"):
                for relevance_index, relevance in relevance_values:
                    positive = relevance > 0.0
                    weighted = relevance * occurrence_counts
                    denominators[relevance_index] += weighted.sum(axis=0)
                    squared_weights[relevance_index] += (
                        relevance * relevance * occurrence_counts
                    ).sum(axis=0)
                    positive_counts[relevance_index] += (
                        positive * occurrence_counts
                    ).sum(axis=0)
                    numerators[relevance_index] += weighted.T @ association_values
                    if relevance_index == 0:
                        masks = np.packbits(positive, axis=1, bitorder="little")
                        np.bitwise_or.at(
                            posterior_pair_topics[:, :masks.shape[1]], positions, masks
                        )

        if corpus_digest.hexdigest() != statistics.corpus_sha256:
            raise ValueError("fit corpus identity differs from pair statistics")
        if invalid_mixture:
            return WeightedCoherenceResult(
                INVALID,
                "nonpositive_or_nonfinite_posterior_mixture",
                (),
            )
        if not np.isfinite(phi_values).all() or (theta_values is not None and not np.isfinite(theta_values).all()):
            raise ValueError("Phi and Theta_fit matrices must be finite")

        for start in range(0, len(pair_counts), _PAIR_CHUNK_SIZE):
            mask_chunk = posterior_pair_topics[start:start + _PAIR_CHUNK_SIZE]
            for topic_index in range(len(topics)):
                distinct_counts[0, topic_index] += np.count_nonzero(
                    mask_chunk[:, topic_index // 8] & (1 << (topic_index % 8))
                )

    observations: list[WeightedCoherenceObservation] = []
    for topic_index, topic_id in enumerate(topics):
        topic_role = "specific" if topic_id in specific else "background"
        for relevance_index, relevance in enumerate(_RELEVANCE_VARIANTS):
            if relevance == "posterior" and theta_values is None:
                continue
            denominator = float(denominators[relevance_index, topic_index])
            square_sum = float(squared_weights[relevance_index, topic_index])
            for association_index, association in enumerate(_ASSOCIATIONS):
                numerator = float(
                    numerators[relevance_index, topic_index, association_index]
                )
                status, reason, value, ess = _observation_value(
                    numerator, denominator, square_sum
                )
                observations.append(
                    WeightedCoherenceObservation(
                        topic_id=topic_id,
                        topic_role=topic_role,
                        relevance=relevance,
                        association=association,
                        scientific_role=_scientific_role(
                            topic_role, relevance, association
                        ),
                        direction="maximize",
                        status=status,
                        reason=reason,
                        value=value,
                        positive_weight_occurrence_pair_count=int(
                            positive_counts[relevance_index, topic_index]
                        ),
                        unordered_distinct_type_pair_count=int(
                            distinct_counts[relevance_index, topic_index]
                        ),
                        effective_sample_size=ess,
                    )
                )
    return WeightedCoherenceResult(VALID, None, tuple(observations))


def score_legacy_coherence(
    statistics: WeightedPairStatistics,
    *,
    fit_vw_lines: Sequence[str],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_fit: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    background_topic_ids: Sequence[str] = (),
    topic_order: Sequence[str] | None = None,
    theta_num_document_passes: int | None = None,
    theta_reuse_theta: bool | None = None,
) -> LegacyCoherenceResult:
    """Score the exact D-117 legacy metrics from final Phi and Theta_fit."""

    _validated_statistics(statistics)
    topics, specific = _topic_layout(
        phi_topic_ids, specific_topic_ids, background_topic_ids, topic_order
    )
    if _identifiers(theta_topic_ids, "theta_topic_ids") != topics:
        raise ValueError("Theta topic identity differs from configured topics")
    identity = _dictionary_identity(
        phi_dictionary_identity, statistics.main_modality
    )
    if (
        _dictionary_identity_sha256(statistics.main_modality, identity)
        != statistics.dictionary_sha256
    ):
        raise ValueError("Phi dictionary identity differs from pair statistics")
    if (
        _identifiers(theta_document_ids, "theta_document_ids")
        != statistics.document_ids
    ):
        raise ValueError("Theta document identity differs from fit documents")
    _check_inference_metadata(theta_num_document_passes, theta_reuse_theta)

    topic_count = len(topics)
    token_rows = {token: index for index, (_, token) in enumerate(identity)}
    phi_values = _matrix(phi, (len(identity), topic_count), "Phi")
    _probability_columns(phi_values, "Phi")
    theta_values = None
    if theta_fit is not None:
        theta_values = _matrix(
            theta_fit, (topic_count, len(statistics.document_ids)), "Theta_fit"
        )
        _probability_columns(theta_values, "Theta_fit")
    sums = {
        metric: np.zeros(topic_count, dtype=np.float64)
        for metric in _LEGACY_TOPIC_METRICS
    }
    supports = {
        metric: np.zeros(topic_count, dtype=np.int64)
        for metric in _LEGACY_TOPIC_METRICS
    }
    focon_sum = 0.0
    focon_support = 0
    line_count = _fit_line_count(fit_vw_lines)
    if line_count != len(statistics.document_ids):
        raise ValueError("fit corpus identity differs from pair statistics")
    digest = _new_corpus_digest(statistics.main_modality, line_count)
    invalid_reason: str | None = None

    for document_index, raw_line in enumerate(fit_vw_lines):
        document_id, tokens = _fit_document(raw_line, statistics.main_modality)
        if document_id != statistics.document_ids[document_index]:
            raise ValueError("fit corpus identity differs from pair statistics")
        _update_corpus_digest(digest, document_id, tokens)
        if invalid_reason is not None:
            continue

        rows = np.fromiter(
            (token_rows.get(token, -1) for token in tokens),
            dtype=np.int64,
            count=len(tokens),
        )
        known = rows >= 0
        known_rows = rows[known]
        if known_rows.size == 0:
            continue
        phi_rows = phi_values[known_rows]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            lexical_masses = phi_rows.sum(axis=1, dtype=np.float64)
            lexical = phi_rows / lexical_masses[:, None]
        if (
            np.any(~np.isfinite(lexical_masses))
            or np.any(lexical_masses <= 0.0)
            or not np.isfinite(lexical).all()
        ):
            invalid_reason = "nonpositive_or_nonfinite_lexical_normalization"
            continue
        lexical_topics = np.full(len(tokens), -1, dtype=np.int64)
        lexical_topics[known] = np.argmax(lexical, axis=1)
        for topic_index in range(topic_count):
            hit_positions = np.flatnonzero(lexical_topics == topic_index)
            if hit_positions.size == 0:
                continue
            cluster_lengths: list[int] = []
            cluster_length = 1
            for delta in np.diff(hit_positions):
                if delta <= 10:
                    cluster_length += 1
                else:
                    cluster_lengths.append(cluster_length)
                    cluster_length = 1
            cluster_lengths.append(cluster_length)
            sums["topicnet_segment_toplen"][topic_index] += float(
                np.mean(cluster_lengths, dtype=np.float64)
            )
            supports["topicnet_segment_toplen"][topic_index] += 1

        if theta_values is None:
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            posterior_weights = phi_rows * theta_values[:, document_index]
            posterior_masses = posterior_weights.sum(axis=1, dtype=np.float64)
            posterior = posterior_weights / posterior_masses[:, None]
        if (
            np.any(~np.isfinite(posterior_masses))
            or np.any(posterior_masses <= 0.0)
            or not np.isfinite(posterior).all()
        ):
            invalid_reason = "nonpositive_or_nonfinite_posterior_mixture"
            continue

        document_length = len(tokens)
        lexical_by_position = np.full(
            (document_length, topic_count), np.nan, dtype=np.float64
        )
        posterior_by_position = np.full_like(lexical_by_position, np.nan)
        lexical_by_position[known] = lexical
        posterior_by_position[known] = posterior
        posterior_topics = np.full(document_length, -1, dtype=np.int64)
        posterior_topics[known] = np.argmax(posterior, axis=1)

        for distance in range(1, min(9, document_length - 1) + 1):
            eligible = known[:-distance] & known[distance:]
            if not np.any(eligible):
                continue
            left_topics = posterior_topics[:-distance][eligible]
            right_topics = posterior_topics[distance:][eligible]
            same_topic = left_topics == right_topics
            if not np.any(same_topic):
                continue
            assigned = left_topics[same_topic]
            left_vectors = lexical_by_position[:-distance][eligible][same_topic]
            right_vectors = lexical_by_position[distance:][eligible][same_topic]
            l2_values = np.linalg.norm(left_vectors - right_vectors, axis=1)
            denominators = np.linalg.norm(left_vectors, axis=1) * np.linalg.norm(
                right_vectors, axis=1
            )
            cosine_values = (
                np.sum(left_vectors * right_vectors, axis=1) / denominators
            )
            sums["semantic_l2"] += np.bincount(
                assigned, weights=l2_values, minlength=topic_count
            )
            sums["semantic_cos"] += np.bincount(
                assigned, weights=cosine_values, minlength=topic_count
            )
            pair_counts = np.bincount(assigned, minlength=topic_count)
            supports["semantic_l2"] += pair_counts
            supports["semantic_cos"] += pair_counts

        if document_length >= 10:
            for start in range(document_length - 9):
                window_known = known[start : start + 10]
                if np.count_nonzero(window_known) < 2:
                    continue
                window = posterior_by_position[start : start + 10][window_known]
                sums["semantic_var"] += np.var(window, axis=0, ddof=0)
                supports["semantic_var"] += 1

        for topic_index in range(topic_count):
            index = 0
            start_positions = np.flatnonzero(posterior_topics == topic_index)
            while topic_count > 1 and index < document_length:
                start_offset = int(np.searchsorted(start_positions, index))
                if start_offset == len(start_positions):
                    break
                current = int(start_positions[start_offset])
                budget = 0.01
                span_length = 0
                while current < document_length and budget >= 0.0:
                    if known[current]:
                        vector = posterior_by_position[current]
                        other_max = float(
                            np.max(
                                np.concatenate(
                                    (vector[:topic_index], vector[topic_index + 1 :])
                                )
                            )
                        )
                        budget += float(vector[topic_index]) - other_max
                    else:
                        budget -= 0.005
                    span_length += 1
                    current += 1
                sums["published_toplen"][topic_index] += span_length
                supports["published_toplen"][topic_index] += 1
                index = current

        adjacent = known[:-1] & known[1:]
        if np.any(adjacent):
            left_vectors = posterior_by_position[:-1][adjacent]
            right_vectors = posterior_by_position[1:][adjacent]
            left_topics = posterior_topics[:-1][adjacent]
            right_topics = posterior_topics[1:][adjacent]
            pair_indices = np.arange(len(left_vectors))
            drift = np.abs(
                left_vectors[pair_indices, left_topics]
                - right_vectors[pair_indices, left_topics]
            ) + np.abs(
                left_vectors[pair_indices, right_topics]
                - right_vectors[pair_indices, right_topics]
            )
            focon_sum += float(drift.sum(dtype=np.float64))
            focon_support += len(drift)

    if digest.hexdigest() != statistics.corpus_sha256:
        raise ValueError("fit corpus identity differs from pair statistics")
    if invalid_reason is not None:
        return LegacyCoherenceResult(
            LEGACY_COHERENCE_SCHEMA, INVALID, invalid_reason, ()
        )
    if not np.isfinite(phi_values).all() or (theta_values is not None and not np.isfinite(theta_values).all()):
        raise ValueError("Phi and Theta_fit matrices must be finite")

    observations: list[LegacyCoherenceObservation] = []
    directions = {
        "semantic_l2": "minimize",
        "semantic_cos": "maximize",
        "semantic_var": "minimize",
        "published_toplen": "maximize",
        "topicnet_segment_toplen": "maximize",
    }
    for topic_index, topic_id in enumerate(topics):
        topic_role = "specific" if topic_id in specific else "background"
        scientific_role = (
            "confirmatory" if topic_role == "specific" else "diagnostic"
        )
        for metric in _LEGACY_TOPIC_METRICS:
            support = int(supports[metric][topic_index])
            observations.append(
                LegacyCoherenceObservation(
                    level="topic",
                    topic_id=topic_id,
                    topic_role=topic_role,
                    metric=metric,
                    scientific_role=scientific_role,
                    direction=directions[metric],
                    status=VALID if support else STRUCTURAL_MISSING,
                    reason=None if support else "no_eligible_units",
                    value=float(sums[metric][topic_index] / support)
                    if support
                    else None,
                    support_count=support,
                )
            )
    observations.append(
        LegacyCoherenceObservation(
            level="model",
            topic_id=None,
            topic_role=None,
            metric="focon",
            scientific_role="confirmatory",
            direction="minimize",
            status=VALID if focon_support else STRUCTURAL_MISSING,
            reason=None if focon_support else "no_eligible_units",
            value=focon_sum / focon_support if focon_support else None,
            support_count=focon_support,
        )
    )
    return LegacyCoherenceResult(
        LEGACY_COHERENCE_SCHEMA, VALID, None, tuple(observations)
    )


def score_standard_coherence(
    statistics: WeightedPairStatistics,
    *,
    fit_vw_lines: Sequence[str],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    background_topic_ids: Sequence[str] = (),
    profiles: Sequence[int] = STANDARD_PROFILES,
    topic_order: Sequence[str] | None = None,
) -> StandardCoherenceResult:
    """Score fit-only UCI/Newman PMI, canonical NPMI, and UMass."""

    _validated_statistics(statistics)
    topics, specific = _topic_layout(
        phi_topic_ids, specific_topic_ids, background_topic_ids, topic_order
    )
    identity = _dictionary_identity(
        phi_dictionary_identity, statistics.main_modality
    )
    if not profiles or any(type(n) is not int or not 2 <= n <= len(identity) for n in profiles):
        raise ValueError("top-word profile sizes must be integers from 2 to vocabulary size")
    if (
        _dictionary_identity_sha256(statistics.main_modality, identity)
        != statistics.dictionary_sha256
    ):
        raise ValueError("Phi dictionary identity differs from pair statistics")
    phi_values = _matrix(phi, (len(identity), len(topics)), "Phi")
    if not np.isfinite(phi_values).all():
        raise ValueError("Phi matrix must be finite")
    _probability_columns(phi_values, "Phi")

    top_rows = np.argsort(-phi_values, axis=0, kind="stable")[
        : max(profiles)
    ]
    relevant_rows = np.unique(top_rows)
    row_positions = {int(row): index for index, row in enumerate(relevant_rows)}
    scored_pairs = {
        (min(int(left), int(right)), max(int(left), int(right)))
        for topic_rows in top_rows.T
        for left_index, left in enumerate(topic_rows)
        for right in topic_rows[left_index + 1 :]
    }
    pair_counts, endpoint_counts, document_bits, audit = _standard_counts(
        statistics,
        fit_vw_lines,
        identity,
        row_positions,
        scored_pairs,
    )

    observations: list[StandardCoherenceObservation] = []
    for topic_index, topic_id in enumerate(topics):
        topic_role = "specific" if topic_id in specific else "background"
        for profile_size in profiles:
            rows = tuple(
                row_positions[int(row)]
                for row in top_rows[:profile_size, topic_index]
            )
            pair_values = _standard_pair_values(
                rows,
                pair_counts,
                endpoint_counts,
                audit.probability_denominator,
            )
            umass = _umass_value(rows, document_bits)
            for metric, outcome in zip(
                _STANDARD_METRICS, (*pair_values, umass), strict=True
            ):
                status, reason, value, support_count = outcome
                observations.append(
                    StandardCoherenceObservation(
                        topic_id=topic_id,
                        topic_role=topic_role,
                        profile_size=profile_size,
                        metric=metric,
                        scientific_role=_standard_scientific_role(
                            topic_role, profile_size, metric
                        ),
                        direction="maximize",
                        status=status,
                        reason=reason,
                        value=value,
                        support_count=support_count,
                    )
                )
    return StandardCoherenceResult(
        STANDARD_COHERENCE_SCHEMA, VALID, None, tuple(observations), audit
    )


def score_cv_coherence(
    statistics: WeightedPairStatistics,
    *,
    fit_vw_lines: Sequence[str],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    background_topic_ids: Sequence[str] = (),
    profiles: Sequence[int] = CV_PROFILES,
    topic_order: Sequence[str] | None = None,
) -> CvCoherenceResult:
    """Score exact Röder C_v from fit-only boolean sliding windows.

    ``statistics`` is only the D-140 immutable identity binding: C_v estimates
    its own probability population in one document-bounded corpus pass.
    """

    _validated_statistics(statistics)
    topics, specific = _topic_layout(
        phi_topic_ids, specific_topic_ids, background_topic_ids, topic_order
    )
    identity = _dictionary_identity(
        phi_dictionary_identity, statistics.main_modality
    )
    if not profiles or any(type(n) is not int or not 2 <= n <= len(identity) for n in profiles):
        raise ValueError("top-word profile sizes must be integers from 2 to vocabulary size")
    if (
        _dictionary_identity_sha256(statistics.main_modality, identity)
        != statistics.dictionary_sha256
    ):
        raise ValueError("Phi dictionary identity differs from pair statistics")
    phi_values = _matrix(phi, (len(identity), len(topics)), "Phi")
    if not np.isfinite(phi_values).all():
        raise ValueError("Phi matrix must be finite")
    _probability_columns(phi_values, "Phi")

    top_rows = np.argsort(-phi_values, axis=0, kind="stable")[: max(profiles)]
    relevant_rows = np.unique(top_rows)
    row_positions = {int(row): index for index, row in enumerate(relevant_rows)}
    token_positions = {
        identity[int(row)][1]: row_positions[int(row)] for row in relevant_rows
    }
    counts, audit = _cv_boolean_window_counts(
        statistics, fit_vw_lines, token_positions
    )
    denominator = audit.probability_denominator
    occurrences = counts[0]
    cooccurrences = counts[1]
    observations: list[CvCoherenceObservation] = []
    profile_coordinate_rows = {
        profile_size: tuple(
            row_positions[int(row)]
            for row in np.unique(top_rows[:profile_size])
        )
        for profile_size in profiles
    }
    for topic_index, topic_id in enumerate(topics):
        topic_role = "specific" if topic_id in specific else "background"
        for profile_size in profiles:
            rows = tuple(
                row_positions[int(row)]
                for row in top_rows[:profile_size, topic_index]
            )
            status, reason, value = _cv_value(
                rows,
                profile_coordinate_rows[profile_size],
                occurrences,
                cooccurrences,
                denominator,
            )
            observations.append(
                CvCoherenceObservation(
                    topic_id=topic_id,
                    topic_role=topic_role,
                    profile_size=profile_size,
                    scientific_role=_cv_scientific_role(topic_role, profile_size),
                    direction="maximize",
                    status=status,
                    reason=reason,
                    value=value,
                )
            )
    return CvCoherenceResult(CV_SCHEMA, VALID, None, tuple(observations), audit)


def _standard_counts(
    statistics: WeightedPairStatistics,
    fit_vw_lines: Sequence[str],
    identity: tuple[tuple[str, str], ...],
    row_positions: dict[int, int],
    scored_pairs: set[tuple[int, int]],
) -> tuple[
    Counter[tuple[int, int]],
    Counter[int],
    tuple[int, ...],
    StandardCoherenceAudit,
]:
    """Build both standard populations in one document-bounded corpus pass."""

    line_count = _fit_line_count(fit_vw_lines)
    if line_count != len(statistics.document_ids):
        raise ValueError("fit corpus identity differs from pair statistics")
    digest = _new_corpus_digest(statistics.main_modality, line_count)
    token_rows = {token: index for index, (_, token) in enumerate(identity)}
    relevant_tokens = {
        identity[row][1]: position for row, position in row_positions.items()
    }
    local_scored_pairs = {
        (row_positions[left], row_positions[right])
        for left, right in scored_pairs
    }
    pair_counts: Counter[tuple[int, int]] = Counter()
    endpoint_counts: Counter[int] = Counter()
    document_bits = [0] * len(row_positions)
    eligible_documents = 0
    occurrence_pairs = 0

    for document_index, raw_line in enumerate(fit_vw_lines):
        document_id, tokens = _fit_document(raw_line, statistics.main_modality)
        if document_id != statistics.document_ids[document_index]:
            raise ValueError("fit corpus identity differs from pair statistics")
        _update_corpus_digest(digest, document_id, tokens)
        local_rows = np.fromiter(
            (relevant_tokens.get(token, -1) for token in tokens),
            dtype=np.int64,
            count=len(tokens),
        )
        for row in np.unique(local_rows[local_rows >= 0]):
            document_bits[int(row)] |= 1 << document_index
        if len(tokens) < STANDARD_WINDOW_SIZE:
            continue
        eligible_documents += 1
        full_rows = np.fromiter(
            (token_rows.get(token, -1) for token in tokens),
            dtype=np.int64,
            count=len(tokens),
        )
        left_count = len(tokens) - STANDARD_WINDOW_SIZE + 1
        for distance in range(1, STANDARD_WINDOW_SIZE):
            full_left = full_rows[:left_count]
            full_right = full_rows[distance : distance + left_count]
            eligible = (full_left >= 0) & (full_right >= 0)
            occurrence_pairs += int(np.count_nonzero(eligible))
            if not np.any(eligible):
                continue
            local_left = local_rows[:left_count][eligible]
            local_right = local_rows[distance : distance + left_count][eligible]
            endpoint_counts.update(int(row) for row in local_left if row >= 0)
            endpoint_counts.update(int(row) for row in local_right if row >= 0)
            relevant = (local_left >= 0) & (local_right >= 0)
            if not np.any(relevant):
                continue
            unordered = np.sort(
                np.column_stack((local_left[relevant], local_right[relevant])),
                axis=1,
            )
            rows, counts = np.unique(unordered, axis=0, return_counts=True)
            pair_counts.update(
                {
                    (int(row[0]), int(row[1])): int(count)
                    for row, count in zip(rows, counts, strict=True)
                    if (int(row[0]), int(row[1])) in local_scored_pairs
                }
            )
    if digest.hexdigest() != statistics.corpus_sha256:
        raise ValueError("fit corpus identity differs from pair statistics")
    return pair_counts, endpoint_counts, tuple(document_bits), StandardCoherenceAudit(
        window_size=STANDARD_WINDOW_SIZE,
        fit_document_count=line_count,
        eligible_document_count=eligible_documents,
        short_document_count=line_count - eligible_documents,
        eligible_occurrence_pair_count=occurrence_pairs,
        probability_denominator=2 * occurrence_pairs,
        relevant_vocabulary_size=len(row_positions),
    )


def _standard_pair_values(
    rows: tuple[int, ...],
    pair_counts: Counter[tuple[int, int]],
    endpoint_counts: Counter[int],
    denominator: int,
) -> tuple[
    tuple[str, str | None, float | None, int],
    tuple[str, str | None, float | None, int],
]:
    """Average observed UCI/Newman PMI and canonical NPMI type pairs."""

    pmi_values: list[float] = []
    npmi_values: list[float] = []
    if denominator > 0:
        for left_index, left in enumerate(rows):
            for right in rows[left_index + 1 :]:
                pair = (left, right) if left < right else (right, left)
                joint_count = pair_counts[pair]
                if joint_count == 0:
                    continue
                left_count = endpoint_counts[left]
                right_count = endpoint_counts[right]
                if left_count <= 0 or right_count <= 0:
                    missing = _standard_missing(
                        "undefined_pair_probability", len(pmi_values)
                    )
                    return missing, missing
                joint_probability = joint_count / denominator
                ratio = joint_probability / (
                    (left_count / denominator) * (right_count / denominator)
                )
                pmi = math.log2(ratio)
                npmi = pmi / -math.log2(joint_probability)
                if not math.isfinite(pmi) or not math.isfinite(npmi):
                    missing = _standard_missing(
                        "nonfinite_pair_score", len(pmi_values)
                    )
                    return missing, missing
                pmi_values.append(pmi)
                npmi_values.append(npmi)
    return _standard_average(pmi_values), _standard_average(npmi_values)


def _standard_average(
    values: list[float],
) -> tuple[str, str | None, float | None, int]:
    if len(values) < 2:
        return _standard_missing("insufficient_valid_pairs", len(values))
    value = float(np.mean(values, dtype=np.float64))
    if not math.isfinite(value):
        return _standard_missing("nonfinite_metric", len(values))
    return VALID, None, value, len(values)


def _standard_missing(
    reason: str, support_count: int
) -> tuple[str, str, None, int]:
    return STRUCTURAL_MISSING, reason, None, support_count


def _umass_value(
    rows: tuple[int, ...], document_bits: tuple[int, ...]
) -> tuple[str, str | None, float | None, int]:
    """Apply source-faithful ordered Mimno/UMass document coherence."""

    value = 0.0
    support_count = 0
    for later_index in range(1, len(rows)):
        later = rows[later_index]
        for earlier in rows[:later_index]:
            denominator = document_bits[earlier].bit_count()
            if denominator == 0:
                return _standard_missing("zero_earlier_document_count", support_count)
            joint = (document_bits[later] & document_bits[earlier]).bit_count()
            term = math.log((joint + 1) / denominator)
            if not math.isfinite(term):
                return _standard_missing("nonfinite_umass_term", support_count)
            value += term
            support_count += 1
    if not math.isfinite(value):
        return _standard_missing("nonfinite_metric", support_count)
    return VALID, None, value, support_count


def _standard_scientific_role(
    topic_role: str, profile_size: int, metric: str
) -> str:
    if topic_role == "background" or metric == "uci_pmi":
        return "diagnostic"
    return "confirmatory" if profile_size == 10 else "sensitivity"


def _cv_boolean_window_counts(
    statistics: WeightedPairStatistics,
    fit_vw_lines: Sequence[str],
    token_positions: dict[str, int],
) -> tuple[tuple[Counter[int], Counter[tuple[int, int]]], CvCoherenceAudit]:
    """Stream fit documents and count boolean sets without crossing boundaries."""

    line_count = _fit_line_count(fit_vw_lines)
    if line_count != len(statistics.document_ids):
        raise ValueError("fit corpus identity differs from pair statistics")
    digest = _new_corpus_digest(statistics.main_modality, line_count)
    occurrences: Counter[int] = Counter()
    cooccurrences: Counter[tuple[int, int]] = Counter()
    short_documents = 0
    window_count = 0
    for document_index, raw_line in enumerate(fit_vw_lines):
        document_id, tokens = _fit_document(raw_line, statistics.main_modality)
        if document_id != statistics.document_ids[document_index]:
            raise ValueError("fit corpus identity differs from pair statistics")
        _update_corpus_digest(digest, document_id, tokens)
        known = [token_positions.get(token, -1) for token in tokens]
        if len(known) < CV_WINDOW_SIZE:
            short_documents += 1
            _cv_add_window(
                set(row for row in known if row >= 0), occurrences, cooccurrences
            )
            window_count += 1
            continue
        active = Counter(row for row in known[:CV_WINDOW_SIZE] if row >= 0)
        for start in range(len(known) - CV_WINDOW_SIZE + 1):
            _cv_add_window(set(active), occurrences, cooccurrences)
            window_count += 1
            if start + CV_WINDOW_SIZE == len(known):
                continue
            leaving, entering = known[start], known[start + CV_WINDOW_SIZE]
            if leaving >= 0:
                active[leaving] -= 1
                if active[leaving] == 0:
                    del active[leaving]
            if entering >= 0:
                active[entering] += 1
    if digest.hexdigest() != statistics.corpus_sha256:
        raise ValueError("fit corpus identity differs from pair statistics")
    return (occurrences, cooccurrences), CvCoherenceAudit(
        window_size=CV_WINDOW_SIZE,
        fit_document_count=line_count,
        short_document_count=short_documents,
        virtual_document_count=short_documents,
        sliding_window_count=window_count - short_documents,
        probability_denominator=window_count,
        segment_count=window_count,
        relevant_vocabulary_size=len(token_positions),
    )


def _cv_add_window(
    rows: set[int],
    occurrences: Counter[int],
    cooccurrences: Counter[tuple[int, int]],
) -> None:
    """Add one boolean virtual document to the bounded C_v population."""

    ordered = sorted(rows)
    occurrences.update(ordered)
    for left_index, left in enumerate(ordered):
        cooccurrences[left, left] += 1
        for right in ordered[left_index + 1 :]:
            cooccurrences[left, right] += 1


def _cv_value(
    rows: tuple[int, ...],
    coordinate_rows: tuple[int, ...],
    occurrences: Counter[int],
    cooccurrences: Counter[tuple[int, int]],
    denominator: int,
) -> tuple[str, str | None, float | None]:
    """Apply S_one_set, NPMI context vectors, and cosine aggregation."""

    context_vectors = np.zeros((len(rows), len(coordinate_rows)), dtype=np.float64)
    topic_rows = set(rows)
    for anchor_index, anchor in enumerate(rows):
        for context_index, context in enumerate(coordinate_rows):
            if context not in topic_rows:
                continue
            pair = (anchor, context) if anchor <= context else (context, anchor)
            with np.errstate(divide="ignore", invalid="ignore"):
                joint = cooccurrences[pair] / denominator
                anchor_probability = occurrences[anchor] / denominator
                context_probability = occurrences[context] / denominator
                numerator = float(
                    np.log(
                        np.divide(
                            joint + _CV_EPSILON,
                            anchor_probability * context_probability,
                        )
                    )
                )
                context_vectors[anchor_index, context_index] = numerator / float(
                    -np.log(joint + _CV_EPSILON)
                )
    if not np.isfinite(context_vectors).all():
        return STRUCTURAL_MISSING, "nonfinite_context_vector", None
    set_vector = context_vectors.sum(axis=0, dtype=np.float64)
    set_norm = float(np.linalg.norm(set_vector))
    if not math.isfinite(set_norm) or set_norm == 0.0:
        return STRUCTURAL_MISSING, "zero_or_nonfinite_set_vector", None
    values: list[float] = []
    for context_vector in context_vectors:
        norm = float(np.linalg.norm(context_vector))
        if not math.isfinite(norm) or norm == 0.0:
            return STRUCTURAL_MISSING, "zero_or_nonfinite_context_vector", None
        cosine = float(np.dot(context_vector, set_vector) / (norm * set_norm))
        if not math.isfinite(cosine):
            return STRUCTURAL_MISSING, "nonfinite_cosine", None
        values.append(cosine)
    value = float(np.mean(values, dtype=np.float64))
    if not math.isfinite(value):
        return STRUCTURAL_MISSING, "nonfinite_cv", None
    return VALID, None, value


def _cv_scientific_role(topic_role: str, profile_size: int) -> str:
    if topic_role == "background":
        return "diagnostic"
    return "confirmatory" if profile_size == 10 else "sensitivity"


def _validated_statistics(
    statistics: WeightedPairStatistics,
) -> tuple[tuple[int, int, int], ...] | np.ndarray:
    if not isinstance(statistics, WeightedPairStatistics):
        raise TypeError("statistics must be WeightedPairStatistics")
    if statistics.schema_version != PAIR_STATISTICS_SCHEMA:
        raise ValueError("pair-statistics schema differs")
    _main_modality(statistics.main_modality)
    if (
        type(statistics.document_ids) is not tuple
        or type(statistics.marginal_counts) is not tuple
    ):
        raise ValueError("pair-statistics sequence schema differs")
    document_ids = _identifiers(statistics.document_ids, "statistics document_ids")
    for digest in (
        statistics.corpus_sha256,
        statistics.dictionary_sha256,
        statistics.identity_sha256,
    ):
        if not _is_sha256(digest):
            raise ValueError("pair-statistics digest schema differs")
    if (
        type(statistics.total_directed_pairs) is not int
        or statistics.total_directed_pairs < 0
        or statistics.total_directed_pairs % 2 != 0
        or len(statistics.marginal_counts) == 0
        or any(
            type(count) is not int or count < 0
            for count in statistics.marginal_counts
        )
    ):
        raise ValueError("pair-statistics count schema differs")
    raw_counts = statistics.directed_pair_counts
    if isinstance(raw_counts, np.ndarray):
        if (
            raw_counts.dtype != np.dtype("<u8")
            or raw_counts.ndim != 2
            or raw_counts.shape[1] != 3
            or not raw_counts.flags.c_contiguous
            or raw_counts.flags.writeable
        ):
            raise ValueError("pair-statistics sparse row schema differs")
    elif type(raw_counts) is not tuple:
        raise ValueError("pair-statistics sequence schema differs")
    else:
        for raw in raw_counts:
            if (
                type(raw) is not tuple
                or len(raw) != 3
                or any(type(value) is not int for value in raw)
                or any(value < 0 for value in raw)
            ):
                raise ValueError("pair-statistics sparse row schema differs")
    counts = raw_counts
    previous: tuple[int, int] | None = None
    derived_marginals = [0] * len(statistics.marginal_counts)
    total = 0
    pair_index = (
        counts.view(_PAIR_ROW_DTYPE).reshape(-1)
        if isinstance(counts, np.ndarray) else None
    )
    for start in range(0, len(counts), _PAIR_CHUNK_SIZE):
        chunk = counts[start:start + _PAIR_CHUNK_SIZE]
        for raw in chunk:
            left, right, count = (int(value) for value in raw)
            if (
                left >= len(derived_marginals)
                or right >= len(derived_marginals)
                or count <= 0
                or (left == right and count % 2 != 0)
                or (previous is not None and (left, right) <= previous)
            ):
                raise ValueError("pair-statistics sparse row value differs")
            derived_marginals[left] += count
            total += count
            previous = left, right
        if pair_index is None:
            for left, right, count in chunk:
                position = bisect_left(counts, (right, left, 0))
                if position == len(counts) or counts[position] != (right, left, count):
                    raise ValueError("pair-statistics directed symmetry differs")
        else:
            reversed_rows = np.empty(len(chunk), dtype=_PAIR_ROW_DTYPE)
            reversed_rows["left"] = chunk[:, 1]
            reversed_rows["right"] = chunk[:, 0]
            reversed_rows["count"] = 0
            positions = np.searchsorted(pair_index, reversed_rows)
            if np.any(positions == len(counts)):
                raise ValueError("pair-statistics directed symmetry differs")
            counterparts = counts[positions]
            if (
                np.any(counterparts[:, 0] != chunk[:, 1])
                or np.any(counterparts[:, 1] != chunk[:, 0])
                or np.any(counterparts[:, 2] != chunk[:, 2])
            ):
                raise ValueError("pair-statistics directed symmetry differs")
    if (
        tuple(derived_marginals) != statistics.marginal_counts
        or total != statistics.total_directed_pairs
        or statistics.identity_sha256
        != _statistics_identity(
            statistics.main_modality,
            document_ids,
            statistics.corpus_sha256,
            statistics.dictionary_sha256,
            statistics.directed_pair_counts,
            statistics.marginal_counts,
            statistics.total_directed_pairs,
        )
    ):
        raise ValueError("pair-statistics identity or values differ")
    return counts


def _statistics_identity(
    main_modality: str,
    document_ids: tuple[str, ...],
    corpus_sha256: str,
    dictionary_sha256: str,
    directed_pair_counts: Sequence[tuple[int, int, int]] | np.ndarray,
    marginal_counts: tuple[int, ...],
    total_directed_pairs: int,
) -> str:
    digest = sha256()
    for value in (
        PAIR_STATISTICS_SCHEMA,
        main_modality,
        corpus_sha256,
        dictionary_sha256,
    ):
        _hash_string(digest, value)
    digest.update(len(document_ids).to_bytes(8, "big"))
    for document_id in document_ids:
        _hash_string(digest, document_id)
    digest.update(len(directed_pair_counts).to_bytes(8, "big"))
    for row in directed_pair_counts:
        for value in row:
            _hash_string(digest, str(value))
    digest.update(len(marginal_counts).to_bytes(8, "big"))
    for value in marginal_counts:
        _hash_string(digest, str(value))
    _hash_string(digest, str(total_directed_pairs))
    return digest.hexdigest()


def _hash_string(digest: object, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))  # type: ignore[attr-defined]
    digest.update(encoded)  # type: ignore[attr-defined]


def _dictionary_identity_sha256(
    main_modality: str, identity: tuple[tuple[str, str], ...]
) -> str:
    digest = sha256()
    for value in (PAIR_STATISTICS_SCHEMA, "dictionary", main_modality):
        _hash_string(digest, value)
    digest.update(len(identity).to_bytes(8, "big"))
    for class_id, token in identity:
        _hash_string(digest, class_id)
        _hash_string(digest, token)
    return digest.hexdigest()


def _corpus_identity(
    main_modality: str,
    documents: tuple[tuple[str, tuple[str, ...]], ...],
) -> str:
    digest = _new_corpus_digest(main_modality, len(documents))
    for document_id, tokens in documents:
        _update_corpus_digest(digest, document_id, tokens)
    return digest.hexdigest()


def _new_corpus_digest(main_modality: str, document_count: int) -> object:
    digest = sha256()
    for value in (PAIR_STATISTICS_SCHEMA, "corpus", main_modality):
        _hash_string(digest, value)
    digest.update(document_count.to_bytes(8, "big"))
    return digest


def _update_corpus_digest(
    digest: object, document_id: str, tokens: Sequence[str]
) -> None:
    _hash_string(digest, document_id)
    digest.update(len(tokens).to_bytes(8, "big"))  # type: ignore[attr-defined]
    for token in tokens:
        _hash_string(digest, token)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _write_pair_run(root: Path, index: int, parts: list[np.ndarray]) -> Path:
    keys, counts = np.unique(np.concatenate(parts), return_counts=True)
    run = root / f"run-{index:06d}.u64le"
    np.column_stack((keys, counts.astype("<u8"))).tofile(run)
    return run


def _merge_pair_runs(
    root: Path, runs: Sequence[Path]
) -> tuple[tuple[tuple[int, int, int], ...] | np.ndarray, int]:
    output = root / "directed-pair-counts.u64le"
    live_bytes = sum(path.stat().st_size for path in runs)
    peak_bytes = live_bytes

    def merge_batch(paths: Sequence[Path], target_path: Path, final: bool) -> int:
        rows: list[tuple[int, ...]] = []
        row_count = 0
        with ExitStack() as stack:
            sources = [stack.enter_context(path.open("rb")) for path in paths]
            buffers = [
                np.fromfile(source, dtype="<u8", count=8192).reshape((-1, 2))
                for source in sources
            ]
            positions = [0] * len(sources)
            heap = [
                (int(buffer[0, 0]), index)
                for index, buffer in enumerate(buffers)
                if len(buffer)
            ]
            heapq.heapify(heap)
            target = stack.enter_context(target_path.open("wb"))

            def advance(index: int) -> None:
                positions[index] += 1
                if positions[index] == len(buffers[index]):
                    buffers[index] = np.fromfile(
                        sources[index], dtype="<u8", count=8192
                    ).reshape((-1, 2))
                    positions[index] = 0
                if len(buffers[index]):
                    heapq.heappush(heap, (int(buffers[index][positions[index], 0]), index))

            while heap:
                key, index = heapq.heappop(heap)
                count = int(buffers[index][positions[index], 1])
                advance(index)
                while heap and heap[0][0] == key:
                    _, index = heapq.heappop(heap)
                    count += int(buffers[index][positions[index], 1])
                    advance(index)
                if count >= 2**64:
                    raise ValueError("directed pair count exceeds uint64")
                rows.append(
                    (key >> 32, key & 0xFFFF_FFFF, count)
                    if final else (key, count)
                )
                row_count += 1
                if len(rows) == 4096:
                    np.asarray(rows, dtype="<u8").tofile(target)
                    rows.clear()
            if rows:
                np.asarray(rows, dtype="<u8").tofile(target)
        return row_count

    current = list(runs)
    pass_index = 0
    while len(current) > _PAIR_MERGE_FAN_IN:
        next_runs: list[Path] = []
        for start in range(0, len(current), _PAIR_MERGE_FAN_IN):
            batch = current[start:start + _PAIR_MERGE_FAN_IN]
            if len(batch) == 1:
                next_runs.extend(batch)
                continue
            merged = root / f"merge-{pass_index:03d}-{start:06d}.u64le"
            merge_batch(batch, merged, final=False)
            merged_bytes = merged.stat().st_size
            peak_bytes = max(peak_bytes, live_bytes + merged_bytes)
            live_bytes += merged_bytes
            for path in batch:
                live_bytes -= path.stat().st_size
                path.unlink()
            next_runs.append(merged)
        current = next_runs
        pass_index += 1
    row_count = merge_batch(current, output, final=True)
    peak_bytes = max(peak_bytes, live_bytes + output.stat().st_size)
    for path in current:
        path.unlink()
    if row_count <= 4096:
        result = tuple(
            tuple(map(int, row))
            for row in np.fromfile(output, dtype="<u8").reshape((-1, 3))
        )
        return result, peak_bytes
    result = np.memmap(output, dtype="<u8", mode="r", shape=(row_count, 3))
    result.flags.writeable = False
    return result, peak_bytes


def _document_pair_rows(
    tokens: Sequence[str], token_rows: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    known = np.fromiter(
        (token_rows.get(token, -1) for token in tokens),
        dtype=np.int64,
        count=len(tokens),
    )
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    for distance in range(1, min(MAX_DISTANCE, len(known) - 1) + 1):
        left, right = known[:-distance], known[distance:]
        eligible = (left >= 0) & (right >= 0)
        left_parts.append(left[eligible])
        right_parts.append(right[eligible])
    if not left_parts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(left_parts), np.concatenate(right_parts)


def _association_value(
    statistics: WeightedPairStatistics,
    left: int,
    right: int,
    count: int,
) -> tuple[float, float, float]:
    total = statistics.total_directed_pairs
    marginals = statistics.marginal_counts
    pair_probability = count / total
    ratio = pair_probability / (
        (marginals[left] / total) * (marginals[right] / total)
    )
    pmi = math.log2(ratio)
    npmi = pmi / -math.log2(pair_probability)
    return pmi, max(pmi, 0.0), npmi


def _observation_value(
    numerator: float, denominator: float, square_sum: float
) -> tuple[str, str | None, float | None, float | None]:
    if not math.isfinite(numerator):
        return STRUCTURAL_MISSING, "nonfinite_numerator", None, None
    if denominator == 0.0:
        return STRUCTURAL_MISSING, "zero_relevance", None, None
    if not math.isfinite(denominator) or denominator < 0.0:
        return STRUCTURAL_MISSING, "nonfinite_relevance", None, None
    if not math.isfinite(square_sum) or square_sum <= 0.0:
        return STRUCTURAL_MISSING, "nonfinite_effective_sample_size", None, None
    value = numerator / denominator
    ess = denominator * denominator / square_sum
    if not math.isfinite(value) or not math.isfinite(ess):
        return STRUCTURAL_MISSING, "nonfinite_derived_value", None, None
    return VALID, None, value, ess


def _scientific_role(
    topic_role: str, relevance: str, association: str
) -> str:
    if topic_role == "background" or association == "pmi":
        return "diagnostic"
    return "confirmatory" if relevance == "posterior" else "sensitivity"


def _dictionary_identity(
    value: Sequence[tuple[str, str]], main_modality: str
) -> tuple[tuple[str, str], ...]:
    _main_modality(main_modality)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("dictionary_identity must be an ordered sequence")
    rows: list[tuple[str, str]] = []
    for raw in value:
        if (
            isinstance(raw, (str, bytes))
            or not isinstance(raw, Sequence)
            or len(raw) != 2
        ):
            raise ValueError("dictionary identity rows must be class/token pairs")
        class_id, token = raw
        if (
            not isinstance(class_id, str)
            or not class_id
            or class_id != main_modality
            or not isinstance(token, str)
            or not token
        ):
            raise ValueError("dictionary identity differs from the main modality")
        rows.append((class_id, token))
    result = tuple(rows)
    if not result or len(set(result)) != len(result):
        raise ValueError("dictionary identity must contain unique non-empty rows")
    if len({token for _, token in result}) != len(result):
        raise ValueError("dictionary token identities must be unique")
    return result


def _main_modality(value: object) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith("@")
        or any(character.isspace() for character in value)
    ):
        raise ValueError("main_modality must be one non-empty modality name")


def _fit_documents(
    vw_lines: Sequence[str], main_modality: str
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    _main_modality(main_modality)
    if isinstance(vw_lines, (str, bytes)) or not isinstance(vw_lines, Sequence):
        raise TypeError("vw_lines must be an ordered sequence")
    if any(not isinstance(line, str) for line in vw_lines):
        raise TypeError("VW lines must be strings")
    documents = parse_vw_documents(vw_lines, main_modality)
    if not documents:
        raise ValueError("fit documents must not be empty")
    return documents


def _fit_line_count(vw_lines: Sequence[str]) -> int:
    if isinstance(vw_lines, (str, bytes)) or not isinstance(vw_lines, Sequence):
        raise TypeError("fit_vw_lines must be an ordered sequence")
    if not vw_lines:
        raise ValueError("fit documents must not be empty")
    return len(vw_lines)


def _fit_document(raw_line: object, main_modality: str) -> tuple[str, tuple[str, ...]]:
    if not isinstance(raw_line, str):
        raise TypeError("VW lines must be strings")
    return parse_vw_documents((raw_line,), main_modality)[0]


def _identifiers(
    value: Sequence[str], name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an ordered sequence")
    identifiers = tuple(value)
    if (
        (not identifiers and not allow_empty)
        or any(not isinstance(item, str) or not item for item in identifiers)
        or len(set(identifiers)) != len(identifiers)
    ):
        raise ValueError(f"{name} must contain unique non-empty strings")
    return identifiers


def _matrix(value: object, shape: tuple[int, int], name: str) -> np.ndarray:
    source = np.asarray(value)
    if source.ndim != 2 or source.dtype.kind not in "iuf" or source.shape != shape:
        raise ValueError(f"{name} matrix shape or type differs")
    result = np.ascontiguousarray(source, dtype=np.float64)
    if np.any(np.isfinite(result) & (result < 0.0)):
        raise ValueError(f"{name} matrix must be non-negative")
    return result


def _probability_columns(value: np.ndarray, name: str) -> None:
    masses = np.where(np.isfinite(value), value, 0.0).sum(
        axis=0, dtype=np.float64
    )
    if not np.allclose(masses, 1.0, rtol=1e-7, atol=1e-12):
        raise ValueError(f"{name} columns must be probability distributions")


@dataclass(frozen=True, slots=True)
class CoherenceScore:
    """Raw model score and the kernel observations for individual topics."""

    metric: str
    direction: str
    value: float | None
    status: str
    reason: str | None
    topics: tuple[WeightedCoherenceObservation | LegacyCoherenceObservation |
                  CvCoherenceObservation | StandardCoherenceObservation, ...]
    valid_topic_count: int | None
    topic_denominator: int | None
    support_count: int | None


def _ordered(value, name):
    if isinstance(value, (str, bytes, Mapping, Set)):
        raise TypeError(f"{name} must be an ordered iterable")
    return iter(value)


def _public_identifiers(value, name, *, allow_empty=False):
    return _identifiers(tuple(_ordered(value, name)), name, allow_empty=allow_empty)


def score_coherence(
    phi: object,
    vocabulary: Iterable[str],
    documents: Iterable[Iterable[str]],
    *,
    metric: str,
    theta: object | None = None,
    topic_ids: Iterable[str] | None = None,
    specific_topic_ids: Iterable[str] | None = None,
    background_topic_ids: Iterable[str] = (),
    top_n: int = 10,
) -> CoherenceScore:
    """Score one measure on ordered fit tokens and aligned probability matrices.

    Phi has shape (words, topics), Theta (topics, documents). Column sums
    must be one. Topic IDs follow the matrix order. Specific topics default
    to the complement of background_topic_ids. The first column wins ties.
    A topic-based model value requires every specific topic to have support.
    FoCon returns one direct model value and an empty tuple of topic scores.
    """
    weighted = {
        f"weighted_{relevance}_{association}": (relevance, association)
        for relevance in _RELEVANCE_VARIANTS for association in _ASSOCIATIONS
    }
    top_word = metric in (*_STANDARD_METRICS, "cv")
    if metric not in weighted and metric not in (*_LEGACY_TOPIC_METRICS, "focon") and not top_word:
        raise ValueError(f"Unknown coherence metric: {metric!r}")
    vocabulary = _public_identifiers(vocabulary, "vocabulary")
    phi_array = np.asarray(phi)
    if phi_array.ndim != 2 or phi_array.shape[0] != len(vocabulary):
        raise ValueError("Phi must have one row per vocabulary entry and one column per topic")
    topics = (tuple(f"topic-{i}" for i in range(phi_array.shape[1])) if topic_ids is None
              else _public_identifiers(topic_ids, "topic_ids"))
    background = _public_identifiers(background_topic_ids, "background_topic_ids", allow_empty=True)
    specific = (tuple(t for t in topics if t not in background) if specific_topic_ids is None
                else _public_identifiers(specific_topic_ids, "specific_topic_ids"))
    _topic_layout(topics, specific, background, topics)
    phi_array = _matrix(phi, (len(vocabulary), len(topics)), "Phi")
    if not np.isfinite(phi_array).all():
        raise ValueError("Phi matrix must be finite")
    _probability_columns(phi_array, "Phi")
    if top_word and (type(top_n) is not int or not 2 <= top_n <= len(vocabulary)):
        raise ValueError("top_n must be an integer from 2 to vocabulary size")
    needs_theta = not (top_word or metric.startswith("weighted_phi_") or metric == "topicnet_segment_toplen")
    if needs_theta and theta is None:
        raise ValueError(f"{metric} requires theta with shape (topics, documents)")
    # Encode token identity so whitespace and VW metacharacters remain literal.
    token_ids = {token: str(i) for i, token in enumerate(vocabulary)}
    dictionary = tuple(("@word", token_id) for token_id in token_ids.values())
    lines = []
    for index, document in enumerate(_ordered(documents, "documents")):
        encoded = []
        for token in _ordered(document, "document tokens"):
            if not isinstance(token, str) or not token:
                raise ValueError("document tokens must be non-empty strings")
            encoded.append(token_ids.get(token, "oov"))
        lines.append(" ".join((str(index), "|@word", *encoded)))
    if theta is not None:
        theta = _matrix(theta, (len(topics), len(lines)), "Theta")
        if not np.isfinite(theta).all():
            raise ValueError("Theta matrix must be finite")
        _probability_columns(theta, "Theta")
    statistics = build_weighted_pair_statistics(lines, dictionary, main_modality="@word")
    common = dict(fit_vw_lines=lines, phi=phi_array, phi_dictionary_identity=dictionary,
                  phi_topic_ids=topics, specific_topic_ids=specific,
                  background_topic_ids=background, topic_order=topics)
    matrices = dict(theta_topic_ids=topics, theta_document_ids=statistics.document_ids, theta_fit=theta if needs_theta else None)
    direction = "minimize" if metric in ("semantic_l2", "semantic_var", "focon") else "maximize"
    if metric in weighted:
        block = score_weighted_coherence(statistics, **common, **matrices)
        rows = tuple(row for row in block.observations if (row.relevance, row.association) == weighted[metric])
    elif metric == "cv":
        block = score_cv_coherence(statistics, **common, profiles=(top_n,))
        rows = block.observations
    elif top_word:
        block = score_standard_coherence(statistics, **common, profiles=(top_n,))
        rows = tuple(row for row in block.observations if row.metric == metric)
    else:
        block = score_legacy_coherence(statistics, **common, **matrices)
        rows = tuple(row for row in block.observations if row.metric == metric)
    if block.status == INVALID:
        return CoherenceScore(metric, direction, None, INVALID, block.reason, (), None, None, None)
    if metric == "focon":
        row, = rows
        return CoherenceScore(metric, direction, row.value, row.status, row.reason, (), None, None, row.support_count)
    values = [row.value for row in rows if row.topic_role == "specific" and row.status == VALID]
    complete = len(values) == len(specific)
    return CoherenceScore(
        metric, direction, math.fsum(values) / len(specific) if complete else None,
        VALID if complete else STRUCTURAL_MISSING,
        None if complete else "incomplete_specific_topic_coverage",
        rows, len(values), len(specific), None,
    )
