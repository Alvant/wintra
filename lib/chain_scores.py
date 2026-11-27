"""Canonical validation-chain consistency for candidate topic models."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
import json
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .data_protocol import canonical_json_bytes
from .reference_chains import (
    EXTRACTORS,
    METHOD_UNAVAILABLE,
    OCCURRENCE_REASONS,
    SUCCEEDED,
    TIE_TOLERANCE,
    ChainExtraction,
)


CHAIN_SCORE_SCHEMA = "intracoh-chain-score-1"
VALID = "VALID"
STRUCTURAL_MISSING = "STRUCTURAL_MISSING"
CHAIN_MISSING_REASONS = (
    "ALL_OOV",
    "LOW_COVERAGE",
    "ZERO_DENOMINATOR",
    "ARGMAX_TIE",
    "NO_COMPARISON_CHAIN",
)
MINIMUM_COVERAGE = 0.80


@dataclass(frozen=True, slots=True)
class ChainScoreContribution:
    """One reference chain's canonical candidate-model contribution."""

    document_id: str
    chain_id: str
    first_occurrence_index: int
    occurrence_count: int
    iv_occurrence_count: int
    coverage: float
    status: str
    reason: str | None
    assigned_topic_id: str | None
    affinity: float | None
    delta: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "affinity": self.affinity,
            "assigned_topic_id": self.assigned_topic_id,
            "chain_id": self.chain_id,
            "coverage": self.coverage,
            "delta": self.delta,
            "document_id": self.document_id,
            "first_occurrence_index": self.first_occurrence_index,
            "iv_occurrence_count": self.iv_occurrence_count,
            "occurrence_count": self.occurrence_count,
            "reason": self.reason,
            "status": self.status,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True)
class TopicChainScore:
    """Chain-consistency mean and support for one specific topic."""

    topic_id: str
    status: str
    reason: str | None
    value: float | None
    support_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "reason": self.reason,
            "status": self.status,
            "support_count": self.support_count,
            "topic_id": self.topic_id,
            "value": self.value,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True)
class ChainScoreResult:
    """Complete chain-micro, document-macro, and topic-macro result."""

    schema_version: str
    dataset: str
    extractor: str
    status: str
    reason: str | None
    document_ids: tuple[str, ...]
    specific_topic_ids: tuple[str, ...]
    contributions: tuple[ChainScoreContribution, ...]
    topics: tuple[TopicChainScore, ...]
    total_chain_count: int
    valid_chain_count: int
    assignment_attempt_count: int
    tie_count: int
    tie_rate: float
    chain_micro_mean: float | None
    document_macro_mean: float | None
    topic_macro_mean: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_ids", tuple(self.document_ids))
        object.__setattr__(self, "specific_topic_ids", tuple(self.specific_topic_ids))
        object.__setattr__(self, "contributions", tuple(self.contributions))
        object.__setattr__(self, "topics", tuple(self.topics))
        if any(type(row) is not ChainScoreContribution for row in self.contributions):
            raise TypeError("contributions must contain ChainScoreContribution values")
        if any(type(row) is not TopicChainScore for row in self.topics):
            raise TypeError("topics must contain TopicChainScore values")

    def to_dict(self) -> dict[str, object]:
        return {
            "assignment_attempt_count": self.assignment_attempt_count,
            "chain_micro_mean": self.chain_micro_mean,
            "contributions": [row.to_dict() for row in self.contributions],
            "dataset": self.dataset,
            "document_ids": list(self.document_ids),
            "document_macro_mean": self.document_macro_mean,
            "extractor": self.extractor,
            "reason": self.reason,
            "schema_version": self.schema_version,
            "specific_topic_ids": list(self.specific_topic_ids),
            "status": self.status,
            "tie_count": self.tie_count,
            "tie_rate": self.tie_rate,
            "topic_macro_mean": self.topic_macro_mean,
            "topics": [row.to_dict() for row in self.topics],
            "total_chain_count": self.total_chain_count,
            "valid_chain_count": self.valid_chain_count,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True)
class _PreparedChain:
    chain: Mapping[str, object]
    occurrence_count: int
    iv_occurrence_count: int
    coverage: float
    affinities: tuple[float, ...] | None
    winner_index: int | None
    reason: str | None


def score_chain_consistency(
    *,
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_validation: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    extraction: ChainExtraction,
) -> ChainScoreResult:
    """Score one validated reference-chain artifact against one candidate model."""

    (documents, document_ids, specific, phi_values, theta_values,
     token_rows, topic_indices) = _score_model_inputs(
        validation_documents, phi, phi_dictionary_identity, phi_topic_ids,
        theta_validation, theta_topic_ids, theta_document_ids, specific_topic_ids,
    )
    chains = _validated_extraction(extraction, documents)

    if extraction.method_status == METHOD_UNAVAILABLE:
        return _unavailable_result(extraction, document_ids, specific)

    document_rows = {document_id: index for index, document_id in enumerate(document_ids)}
    prepared = tuple(
        _prepare_chain(
            chain,
            documents[document_rows[str(chain["document_id"])]][1],
            document_rows[str(chain["document_id"])],
            phi_values,
            theta_values,
            token_rows,
            topic_indices,
        )
        for chain in chains
    )
    return _result(extraction, document_ids, specific, _chain_contributions(prepared, specific))


def score_annotated_chains(
    *,
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_validation: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    dataset: str,
    chains: Sequence[Mapping[str, object]],
    minimum_length: int,
    allow_singletons: bool = False,
    allow_threshold_three: bool = False,
) -> ChainScoreResult:
    """Score externally annotated position groups after full-length filtering."""

    (documents, document_ids, specific, phi_values, theta_values,
     token_rows, topic_indices) = _score_model_inputs(
        validation_documents, phi, phi_dictionary_identity, phi_topic_ids,
        theta_validation, theta_topic_ids, theta_document_ids, specific_topic_ids,
        allow_zero_iv_theta=True,
    )
    selected = _validated_annotated_chains(chains, documents, minimum_length, allow_singletons=allow_singletons, allow_threshold_three=allow_threshold_three)
    metadata = ChainExtraction(
        _nonempty_string(dataset, "dataset"), "llm", document_ids, (), (), (),
    )
    document_rows = {document_id: index for index, document_id in enumerate(document_ids)}
    prepared = tuple(
        _prepare_chain(
            chain, documents[document_rows[str(chain["document_id"])]][1],
            document_rows[str(chain["document_id"])], phi_values, theta_values,
            token_rows, topic_indices,
        )
        for chain in selected
    )
    return _result(metadata, document_ids, specific, _chain_contributions(prepared, specific))


def _validated_annotated_chains(
    chains: Sequence[Mapping[str, object]],
    documents: tuple[tuple[str, tuple[str, ...]], ...],
    minimum_length: int,
    *,
    allow_singletons: bool = False,
    allow_threshold_three: bool = False,
) -> tuple[Mapping[str, object], ...]:
    if type(allow_singletons) is not bool:
        raise ValueError("allow_singletons must be a boolean")
    if type(allow_threshold_three) is not bool:
        raise ValueError("allow_threshold_three must be a boolean")
    allowed = ((1, 2, 5, 10) if allow_singletons else (2, 5, 10)) + ((3,) if allow_threshold_three else ())
    if type(minimum_length) is not int or minimum_length not in allowed:
        raise ValueError("minimum_length must be 2, 5 or 10; 1 requires allow_singletons; 3 requires allow_threshold_three")
    if isinstance(chains, (str, bytes)) or not isinstance(chains, Sequence):
        raise TypeError("annotated chains must be an ordered sequence")
    document_order = {document_id: index for index, (document_id, _) in enumerate(documents)}
    document_tokens = dict(documents)
    identities = set()
    labels = set()
    positions: dict[str, set[int]] = defaultdict(set)
    previous = None
    selected = []
    for raw in chains:
        row = _object(
            raw, {"chain_id", "document_id", "label_id", "occurrence_indices"},
            "annotated chain",
        )
        document_id = _nonempty_string(row["document_id"], "chain document_id")
        chain_id = _nonempty_string(row["chain_id"], "chain_id")
        label_id = _nonempty_string(row["label_id"], "label_id")
        if label_id in {"NONE", "OTHER", "AMBIGUOUS"}:
            raise ValueError("special annotation labels cannot form chains")
        if (document_id not in document_tokens
            or (document_id, chain_id) in identities
            or (document_id, label_id) in labels):
            raise ValueError("annotated chain identity differs")
        identities.add((document_id, chain_id))
        labels.add((document_id, label_id))
        raw_indices = row["occurrence_indices"]
        if isinstance(raw_indices, (str, bytes)) or not isinstance(raw_indices, Sequence):
            raise ValueError("occurrence_indices must be an ordered sequence")
        indices = tuple(raw_indices)
        if (len(indices) < (1 if allow_singletons else 2)
            or any(type(index) is not int or index < 0 for index in indices)
            or indices != tuple(sorted(set(indices)))
            or indices[-1] >= len(document_tokens[document_id])
            or positions[document_id].intersection(indices)):
            raise ValueError("annotated chain occurrence sequence differs")
        positions[document_id].update(indices)
        key = (document_order[document_id], indices[0], chain_id)
        if previous is not None and key <= previous:
            raise ValueError("annotated chain order differs")
        previous = key
        if len(indices) >= minimum_length:
            selected.append(dict(row, first_occurrence_index=indices[0]))
    return tuple(selected)


def score_chain_consistency_streaming(
    *,
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_validation: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    dataset: str,
    extractor: str,
    occurrences_path: str | Path | None,
    chains_path: str | Path | None,
    summary: Mapping[str, object],
    method_status: str = SUCCEEDED,
    method_reason: str | None = None,
) -> ChainScoreResult:
    """Validate canonical reference streams one document at a time and score them.

    Source manifest, lineage and bank audits belong to the artifact reader. This
    function checks every occurrence, chain and summary without retaining global
    reference rows; returned contributions keep the original global reduction order.
    """

    (documents, document_ids, specific, phi_values, theta_values,
     token_rows, topic_indices) = _score_model_inputs(
        validation_documents, phi, phi_dictionary_identity, phi_topic_ids,
        theta_validation, theta_topic_ids, theta_document_ids, specific_topic_ids,
    )
    metadata = ChainExtraction(
        dataset, extractor, document_ids, (), (),
        tuple((reason, 0) for reason in OCCURRENCE_REASONS),
        method_status=method_status, method_reason=method_reason,
    )
    # Validate identity/status even for an empty canonical document population.
    _validated_extraction(
        ChainExtraction(
            dataset, extractor, (), (), (), metadata.reason_counts,
            method_status=method_status, method_reason=method_reason,
        ), (),
    )
    if method_status == METHOD_UNAVAILABLE:
        if occurrences_path is not None or chains_path is not None:
            raise ValueError("METHOD_UNAVAILABLE reference streams must be absent")
        if canonical_json_bytes(summary) != canonical_json_bytes(metadata.to_summary()):
            raise ValueError("chain summary differs from reference streams")
        return _unavailable_result(metadata, document_ids, specific)
    if occurrences_path is None or chains_path is None:
        raise ValueError("successful reference streams must be present")

    expected_summary = metadata.to_summary()
    reasons = Counter()
    contributions: list[ChainScoreContribution] = []
    with Path(occurrences_path).open("rb") as occurrence_stream, Path(chains_path).open("rb") as chain_stream:
        occurrences = iter(_canonical_reference_rows(occurrence_stream))
        chains = iter(_canonical_reference_rows(chain_stream))
        next_chain = next(chains, None)
        for document_index, (document_id, tokens) in enumerate(documents):
            rows = []
            for _ in tokens:
                row = next(occurrences, None)
                if row is None:
                    raise ValueError("chain occurrences differ from canonical validation tokens")
                rows.append(row)
            document_chains = []
            while next_chain is not None and next_chain.get("document_id") == document_id:
                document_chains.append(next_chain)
                next_chain = next(chains, None)
            counts = Counter(row.get("reason") for row in rows)
            local = ChainExtraction(
                dataset, extractor, (document_id,), tuple(rows), tuple(document_chains),
                tuple((reason, counts[reason]) for reason in OCCURRENCE_REASONS),
            )
            validated = _validated_extraction(local, ((document_id, tokens),))
            local_summary = local.to_summary()
            for name in (
                "chain_count", "empty_document_count", "occurrence_count",
                "short_chain_count", "short_chain_occurrences", "valid_chain_occurrences",
            ):
                # Empty-document count was initialized for all documents above.
                if name != "empty_document_count":
                    expected_summary[name] += local_summary[name]
                elif validated:
                    expected_summary[name] -= 1
            reasons.update(counts)
            prepared = tuple(
                _prepare_chain(
                    chain, tokens, document_index, phi_values, theta_values,
                    token_rows, topic_indices,
                )
                for chain in validated
            )
            contributions.extend(_chain_contributions(prepared, specific))
        if next(occurrences, None) is not None:
            raise ValueError("chain occurrences differ from canonical validation tokens")
        if next_chain is not None:
            raise ValueError("reference chain order or inventory differs")
    expected_summary["reason_counts"] = {reason: reasons[reason] for reason in OCCURRENCE_REASONS}
    if canonical_json_bytes(summary) != canonical_json_bytes(expected_summary):
        raise ValueError("chain summary differs from reference streams")
    return _result(metadata, document_ids, specific, tuple(contributions))


def _canonical_reference_rows(stream: BinaryIO) -> Iterator[Mapping[str, object]]:
    for raw in stream:
        row = json.loads(raw)
        if not isinstance(row, dict) or raw != canonical_json_bytes(row) + b"\n":
            raise ValueError("reference JSONL row is not canonical")
        yield row


def _score_model_inputs(
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_validation: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    *,
    allow_zero_iv_theta: bool = False,
) -> tuple[
    tuple[tuple[str, tuple[str, ...]], ...], tuple[str, ...], tuple[str, ...],
    np.ndarray, np.ndarray, dict[str, int], tuple[int, ...],
]:
    documents = _documents(validation_documents)
    document_ids = tuple(document_id for document_id, _ in documents)
    topics = _identifiers(phi_topic_ids, "phi_topic_ids")
    if _identifiers(theta_topic_ids, "theta_topic_ids") != topics:
        raise ValueError("Theta topic identity differs from Phi topic identity")
    specific = _identifiers(specific_topic_ids, "specific_topic_ids")
    if len(specific) != 20 or not set(specific).issubset(topics):
        raise ValueError("specific_topic_ids must be exactly 20 Phi topic IDs")
    if (
        _identifiers(theta_document_ids, "theta_document_ids", allow_empty=True)
        != document_ids
    ):
        raise ValueError("Theta document identity differs from validation documents")
    identity, token_rows = _dictionary(phi_dictionary_identity)
    phi_values = _probability_matrix(phi, (len(identity), len(topics)), "Phi")
    theta_values = _probability_matrix(
        theta_validation, (len(topics), len(documents)), "Theta_validation",
        allow_zero_columns=tuple(
            not any(token in token_rows for token in tokens) for _, tokens in documents
        ) if allow_zero_iv_theta else (),
    )
    topic_indices = tuple(topics.index(topic_id) for topic_id in specific)
    return documents, document_ids, specific, phi_values, theta_values, token_rows, topic_indices


def _chain_contributions(
    prepared: tuple[_PreparedChain, ...], specific: tuple[str, ...],
) -> tuple[ChainScoreContribution, ...]:
    comparable: dict[str, list[_PreparedChain]] = defaultdict(list)
    for item in prepared:
        if item.affinities is not None:
            comparable[str(item.chain["document_id"])].append(item)

    contributions: list[ChainScoreContribution] = []
    for item in prepared:
        chain = item.chain
        assigned_topic: str | None = None
        affinity: float | None = None
        delta: float | None = None
        reason = item.reason
        if item.winner_index is not None:
            assigned_topic = specific[item.winner_index]
            if item.affinities is None:
                raise AssertionError("assigned chain lacks affinities")
            affinity = item.affinities[item.winner_index]
            if reason is None:
                comparisons = [
                    other.affinities[item.winner_index]  # type: ignore[index]
                    for other in comparable[str(chain["document_id"])]
                    if other is not item
                ]
                if not comparisons:
                    reason = "NO_COMPARISON_CHAIN"
                else:
                    delta = affinity - max(comparisons)
        contributions.append(
            ChainScoreContribution(
                document_id=str(chain["document_id"]),
                chain_id=str(chain["chain_id"]),
                first_occurrence_index=int(chain["first_occurrence_index"]),
                occurrence_count=item.occurrence_count,
                iv_occurrence_count=item.iv_occurrence_count,
                coverage=item.coverage,
                status=VALID if delta is not None else STRUCTURAL_MISSING,
                reason=None if delta is not None else reason,
                assigned_topic_id=assigned_topic,
                affinity=affinity,
                delta=delta,
            )
        )
    return tuple(contributions)


def validate_chain_score_payload(
    value: Mapping[str, object],
    *,
    expected_extraction: ChainExtraction,
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    phi_dictionary_identity: Sequence[tuple[str, str]],
    expected_specific_topic_ids: Sequence[str],
) -> ChainScoreResult:
    """Independently validate serialized CHAIN_SCORE identities and reductions."""

    canonical_documents = _documents(validation_documents)
    expected_chains = _validated_extraction(expected_extraction, canonical_documents)
    return _validate_score_payload(
        value, expected_extraction, canonical_documents, expected_chains,
        phi_dictionary_identity, expected_specific_topic_ids,
    )


def validate_annotated_chain_score_payload(
    value: Mapping[str, object],
    *,
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    phi: object,
    phi_dictionary_identity: Sequence[tuple[str, str]],
    phi_topic_ids: Sequence[str],
    theta_validation: object,
    theta_topic_ids: Sequence[str],
    theta_document_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    dataset: str,
    chains: Sequence[Mapping[str, object]],
    minimum_length: int,
    allow_singletons: bool = False,
    allow_threshold_three: bool = False,
) -> ChainScoreResult:
    """Validate annotation identities, support and reductions without rescoring.

    Scientific affinity validation belongs to the caller's initial model scoring;
    retained payload validation does not recompute posteriors.
    """

    documents, document_ids, specific, *_ = _score_model_inputs(
        validation_documents, phi, phi_dictionary_identity, phi_topic_ids,
        theta_validation, theta_topic_ids, theta_document_ids, specific_topic_ids,
        allow_zero_iv_theta=True,
    )
    selected = _validated_annotated_chains(chains, documents, minimum_length, allow_singletons=allow_singletons, allow_threshold_three=allow_threshold_three)
    metadata = ChainExtraction(
        _nonempty_string(dataset, "dataset"), "llm", document_ids, (), (), (),
    )
    return _validate_score_payload(
        value, metadata, documents, selected, phi_dictionary_identity, specific,
        allow_singletons=allow_singletons,
    )


def _validate_score_payload(
    value: Mapping[str, object],
    expected_extraction: ChainExtraction,
    canonical_documents: tuple[tuple[str, tuple[str, ...]], ...],
    expected_chains: tuple[Mapping[str, object], ...],
    phi_dictionary_identity: Sequence[tuple[str, str]],
    expected_specific_topic_ids: Sequence[str],
    *,
    allow_singletons: bool = False,
) -> ChainScoreResult:
    root = _object(
        value,
        {
            "assignment_attempt_count",
            "chain_micro_mean",
            "contributions",
            "dataset",
            "document_ids",
            "document_macro_mean",
            "extractor",
            "reason",
            "schema_version",
            "specific_topic_ids",
            "status",
            "tie_count",
            "tie_rate",
            "topic_macro_mean",
            "topics",
            "total_chain_count",
            "valid_chain_count",
        },
        "chain-score payload",
    )
    expected_documents = tuple(
        document_id for document_id, _ in canonical_documents
    )
    _, token_rows = _dictionary(phi_dictionary_identity)
    documents = _string_array(root["document_ids"], "document_ids", allow_empty=True)
    topics = _string_array(root["specific_topic_ids"], "specific_topic_ids")
    expected_topics = _identifiers(
        expected_specific_topic_ids, "expected_specific_topic_ids"
    )
    if len(expected_topics) != 20:
        raise ValueError("expected chain-score identities differ")
    if (
        root["schema_version"] != CHAIN_SCORE_SCHEMA
        or root["dataset"] != expected_extraction.dataset
        or root["extractor"] != expected_extraction.extractor
        or documents != expected_documents
        or topics != expected_topics
    ):
        raise ValueError("chain-score envelope or canonical identity differs")

    raw_contributions = _array(root["contributions"], "contributions")
    contributions = tuple(
        _payload_contribution(raw, index, documents, topics, allow_singletons=allow_singletons)
        for index, raw in enumerate(raw_contributions)
    )
    order = {document_id: index for index, document_id in enumerate(documents)}
    keys = tuple(
        (order[row.document_id], row.first_occurrence_index, row.chain_id)
        for row in contributions
    )
    identities = tuple((row.document_id, row.chain_id) for row in contributions)
    if keys != tuple(sorted(keys)) or len(set(identities)) != len(identities):
        raise ValueError("contribution order or chain identity differs")
    if len(contributions) != len(expected_chains):
        raise ValueError("contribution inventory differs from reference chains")
    document_tokens = dict(canonical_documents)
    for row, chain in zip(contributions, expected_chains, strict=True):
        chain_document_id = str(chain["document_id"])
        indices = tuple(chain["occurrence_indices"])  # type: ignore[arg-type]
        expected_iv_count = sum(
            document_tokens[chain_document_id][index] in token_rows
            for index in indices
        )
        if (
            row.document_id != chain_document_id
            or row.chain_id != chain["chain_id"]
            or row.first_occurrence_index != chain["first_occurrence_index"]
            or row.occurrence_count != len(indices)
            or row.iv_occurrence_count != expected_iv_count
            or row.coverage != expected_iv_count / len(indices)
        ):
            raise ValueError("contribution differs from its reference chain")
    comparison_ready_by_document = Counter(
        row.document_id
        for row in contributions
        if row.status == VALID
        or row.reason in {"ARGMAX_TIE", "NO_COMPARISON_CHAIN"}
    )
    if any(
        (row.reason == "NO_COMPARISON_CHAIN")
        != (comparison_ready_by_document[row.document_id] == 1)
        for row in contributions
        if row.status == VALID or row.reason == "NO_COMPARISON_CHAIN"
    ):
        raise ValueError("comparison-chain status differs from document support")

    raw_topics = _array(root["topics"], "topics")
    topic_rows = tuple(
        _payload_topic(raw, index, topic_id, contributions)
        for index, (raw, topic_id) in enumerate(
            zip(raw_topics, topics, strict=True)
        )
    ) if len(raw_topics) == len(topics) else ()
    if len(topic_rows) != len(topics):
        raise ValueError("topic summary inventory differs")

    total = len(contributions)
    valid = sum(row.status == VALID for row in contributions)
    attempts = sum(
        row.status == VALID
        or row.reason in {"ARGMAX_TIE", "NO_COMPARISON_CHAIN"}
        for row in contributions
    )
    ties = sum(row.reason == "ARGMAX_TIE" for row in contributions)
    tie_rate = ties / attempts if attempts else 0.0
    valid_rows = tuple(row for row in contributions if row.status == VALID)
    chain_micro, document_macro, topic_macro = _aggregates(valid_rows, documents, topics)

    status = root["status"]
    reason = root["reason"]
    if status == METHOD_UNAVAILABLE:
        if (
            expected_extraction.method_status != METHOD_UNAVAILABLE
            or reason != expected_extraction.method_reason
            or contributions
            or any(row.reason != METHOD_UNAVAILABLE for row in topic_rows)
        ):
            raise ValueError("METHOD_UNAVAILABLE chain-score sentinel differs")
    else:
        if expected_extraction.method_status == METHOD_UNAVAILABLE:
            raise ValueError("METHOD_UNAVAILABLE chain-score sentinel differs")
        expected_status = VALID if valid else STRUCTURAL_MISSING
        expected_reason = None if valid else "no_valid_chain_deltas"
        if (
            (status, reason) != (expected_status, expected_reason)
            or any(
                row.status == STRUCTURAL_MISSING
                and row.reason != "NO_ASSIGNED_CHAINS"
                for row in topic_rows
            )
        ):
            raise ValueError("chain-score status or reason differs from contributions")
    if (
        _integer(root["total_chain_count"], "total_chain_count") != total
        or _integer(root["valid_chain_count"], "valid_chain_count") != valid
        or _integer(root["assignment_attempt_count"], "assignment_attempt_count")
        != attempts
        or _integer(root["tie_count"], "tie_count") != ties
        or _finite(root["tie_rate"], "tie_rate") != tie_rate
        or _optional_finite(root["chain_micro_mean"], "chain_micro_mean") != chain_micro
        or _optional_finite(root["document_macro_mean"], "document_macro_mean") != document_macro
        or _optional_finite(root["topic_macro_mean"], "topic_macro_mean") != topic_macro
    ):
        raise ValueError("chain-score counts or aggregate values differ")
    return ChainScoreResult(
        CHAIN_SCORE_SCHEMA,
        expected_extraction.dataset,
        expected_extraction.extractor,
        status,  # type: ignore[arg-type]
        reason,  # type: ignore[arg-type]
        documents,
        topics,
        contributions,
        topic_rows,
        total,
        valid,
        attempts,
        ties,
        tie_rate,
        chain_micro,
        document_macro,
        topic_macro,
    )


def _prepare_chain(
    chain: Mapping[str, object],
    document_tokens: tuple[str, ...],
    document_index: int,
    phi: np.ndarray,
    theta: np.ndarray,
    token_rows: Mapping[str, int],
    topic_indices: tuple[int, ...],
) -> _PreparedChain:
    indices = tuple(chain["occurrence_indices"])  # type: ignore[arg-type]
    rows = tuple(
        token_rows[token]
        for token in (document_tokens[index] for index in indices)
        if token in token_rows
    )
    count = len(indices)
    iv_count = len(rows)
    coverage = iv_count / count
    if iv_count == 0:
        return _PreparedChain(chain, count, 0, coverage, None, None, "ALL_OOV")
    if coverage < MINIMUM_COVERAGE:
        return _PreparedChain(chain, count, iv_count, coverage, None, None, "LOW_COVERAGE")
    posterior_rows: list[np.ndarray] = []
    for token_index in rows:
        with np.errstate(over="ignore", invalid="ignore"):
            weights = phi[token_index] * theta[:, document_index]
            denominator = float(weights.sum(dtype=np.float64))
        if not math.isfinite(denominator):
            raise ValueError("candidate posterior denominator is non-finite")
        if denominator <= 0.0:
            return _PreparedChain(
                chain, count, iv_count, coverage, None, None, "ZERO_DENOMINATOR"
            )
        posterior_rows.append(weights / denominator)
    affinity_values = np.mean(np.stack(posterior_rows), axis=0, dtype=np.float64)
    affinities = tuple(float(affinity_values[index]) for index in topic_indices)
    if any(not math.isfinite(value) for value in affinities):
        raise ValueError("candidate chain affinity is non-finite")
    ranked = sorted(
        range(len(affinities)), key=lambda index: (-affinities[index], index)
    )
    if affinities[ranked[0]] - affinities[ranked[1]] <= TIE_TOLERANCE:
        return _PreparedChain(
            chain, count, iv_count, coverage, affinities, None, "ARGMAX_TIE"
        )
    return _PreparedChain(chain, count, iv_count, coverage, affinities, ranked[0], None)


def _result(
    extraction: ChainExtraction,
    document_ids: tuple[str, ...],
    specific: tuple[str, ...],
    contributions: tuple[ChainScoreContribution, ...],
) -> ChainScoreResult:
    valid_rows = tuple(row for row in contributions if row.status == VALID)
    topics = _topic_summaries(specific, valid_rows)
    chain_micro, document_macro, topic_macro = _aggregates(
        valid_rows, document_ids, specific
    )
    attempts = sum(
        row.status == VALID
        or row.reason in {"ARGMAX_TIE", "NO_COMPARISON_CHAIN"}
        for row in contributions
    )
    ties = sum(row.reason == "ARGMAX_TIE" for row in contributions)
    return ChainScoreResult(
        CHAIN_SCORE_SCHEMA,
        extraction.dataset,
        extraction.extractor,
        VALID if valid_rows else STRUCTURAL_MISSING,
        None if valid_rows else "no_valid_chain_deltas",
        document_ids,
        specific,
        contributions,
        topics,
        len(contributions),
        len(valid_rows),
        attempts,
        ties,
        ties / attempts if attempts else 0.0,
        chain_micro,
        document_macro,
        topic_macro,
    )


def _unavailable_result(
    extraction: ChainExtraction,
    document_ids: tuple[str, ...],
    specific: tuple[str, ...],
) -> ChainScoreResult:
    return ChainScoreResult(
        CHAIN_SCORE_SCHEMA,
        extraction.dataset,
        extraction.extractor,
        METHOD_UNAVAILABLE,
        extraction.method_reason,
        document_ids,
        specific,
        (),
        tuple(
            TopicChainScore(topic_id, STRUCTURAL_MISSING, METHOD_UNAVAILABLE, None, 0)
            for topic_id in specific
        ),
        0,
        0,
        0,
        0,
        0.0,
        None,
        None,
        None,
    )


def _topic_summaries(
    topics: tuple[str, ...], rows: tuple[ChainScoreContribution, ...]
) -> tuple[TopicChainScore, ...]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        values[row.assigned_topic_id].append(row.delta)  # type: ignore[index, arg-type]
    return tuple(
        TopicChainScore(
            topic_id,
            VALID if values[topic_id] else STRUCTURAL_MISSING,
            None if values[topic_id] else "NO_ASSIGNED_CHAINS",
            math.fsum(values[topic_id]) / len(values[topic_id])
            if values[topic_id]
            else None,
            len(values[topic_id]),
        )
        for topic_id in topics
    )


def _aggregates(
    rows: tuple[ChainScoreContribution, ...],
    document_ids: tuple[str, ...],
    topic_ids: tuple[str, ...],
) -> tuple[float | None, float | None, float | None]:
    if not rows:
        return None, None, None
    deltas = [row.delta for row in rows]
    by_document: dict[str, list[float]] = defaultdict(list)
    by_topic: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_document[row.document_id].append(row.delta)  # type: ignore[arg-type]
        by_topic[row.assigned_topic_id].append(row.delta)  # type: ignore[index, arg-type]
    document_means = [
        math.fsum(by_document[document_id]) / len(by_document[document_id])
        for document_id in document_ids
        if by_document[document_id]
    ]
    topic_means = [
        math.fsum(by_topic[topic_id]) / len(by_topic[topic_id])
        for topic_id in topic_ids
        if by_topic[topic_id]
    ]
    return (
        math.fsum(deltas) / len(deltas),  # type: ignore[arg-type]
        math.fsum(document_means) / len(document_means),
        math.fsum(topic_means) / len(topic_means),
    )


def _validated_extraction(
    extraction: ChainExtraction,
    documents: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[Mapping[str, object], ...]:
    if type(extraction) is not ChainExtraction:
        raise TypeError("extraction must be a ChainExtraction")
    if (
        not isinstance(extraction.dataset, str)
        or not extraction.dataset
        or extraction.extractor not in EXTRACTORS
    ):
        raise ValueError("chain dataset or extractor identity differs")
    document_ids = tuple(document_id for document_id, _ in documents)
    if tuple(extraction.document_ids) != document_ids:
        raise ValueError("chain document identity differs from validation documents")
    if extraction.method_status == METHOD_UNAVAILABLE:
        if (
            extraction.extractor == "tfidf"
            or not isinstance(extraction.method_reason, str)
            or not extraction.method_reason.strip()
            or extraction.occurrences
            or extraction.chains
            or extraction.tfidf_bank
            or tuple(extraction.reason_counts)
            != tuple((reason, 0) for reason in OCCURRENCE_REASONS)
        ):
            raise ValueError("METHOD_UNAVAILABLE chain sentinel differs")
        return ()
    if extraction.method_status != SUCCEEDED or extraction.method_reason is not None:
        raise ValueError("chain extraction status or reason differs")

    token_lookup = dict(documents)
    expected_occurrences = (
        (document_id, index, token)
        for document_id, tokens in documents
        for index, token in enumerate(tokens)
    )
    accepted: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    reasons = Counter()
    for raw in extraction.occurrences:
        row = _object(
            raw,
            {
                "chain_id", "document_id", "document_labels", "label_match",
                "mapped_label", "margin", "occurrence_index", "posterior",
                "reason", "token",
            },
            "chain occurrence",
        )
        document_id = _nonempty_string(row["document_id"], "occurrence document_id")
        token = _nonempty_string(row["token"], "occurrence token")
        index = _integer(row["occurrence_index"], "occurrence_index")
        reason = row["reason"]
        if reason not in OCCURRENCE_REASONS:
            raise ValueError("chain occurrence reason differs")
        _unique_string_list(
            row["document_labels"], "document_labels", allow_empty=True
        )
        if reason == "ACCEPTED":
            chain_id = _nonempty_string(row["chain_id"], "occurrence chain_id")
            _nonempty_string(row["mapped_label"], "occurrence mapped_label")
            if type(row["label_match"]) is not bool:
                raise ValueError("accepted occurrence label_match must be boolean")
            accepted[document_id, chain_id].append(row)
        elif any(
            row[name] is not None
            for name in ("chain_id", "mapped_label", "label_match")
        ):
            raise ValueError("rejected occurrence contains a chain assignment")
        numeric = reason not in {"OOV", "NONFINITE_DENOMINATOR", "ZERO_DENOMINATOR"}
        if numeric:
            for name in ("posterior", "margin"):
                if _finite(row[name], f"occurrence {name}") < 0.0:
                    raise ValueError("occurrence posterior and margin must be non-negative")
        elif row["posterior"] is not None or row["margin"] is not None:
            raise ValueError("undefined occurrence posterior and margin must be null")
        if (document_id, index, token) != next(expected_occurrences, None):
            raise ValueError("chain occurrences differ from canonical validation tokens")
        reasons[reason] += 1
    if next(expected_occurrences, None) is not None:
        raise ValueError("chain occurrences differ from canonical validation tokens")
    if tuple(extraction.reason_counts) != tuple(
        (reason, reasons[reason]) for reason in OCCURRENCE_REASONS
    ):
        raise ValueError("chain occurrence reason counts differ")

    chains: list[Mapping[str, object]] = []
    previous: tuple[int, int, str] | None = None
    document_order = {
        document_id: index for index, document_id in enumerate(document_ids)
    }
    identities = set()
    for raw in extraction.chains:
        chain = _object(
            raw,
            {
                "chain_id", "document_id", "document_labels",
                "first_occurrence_index", "label_match", "length", "mapped_label",
                "occurrence_indices", "tokens",
            },
            "reference chain",
        )
        document_id = _nonempty_string(chain["document_id"], "chain document_id")
        chain_id = _nonempty_string(chain["chain_id"], "chain_id")
        if document_id not in token_lookup or (document_id, chain_id) in identities:
            raise ValueError("chain identity differs")
        identities.add((document_id, chain_id))
        _nonempty_string(chain["mapped_label"], "mapped_label")
        _unique_string_list(
            chain["document_labels"], "document_labels", allow_empty=True
        )
        if type(chain["label_match"]) is not bool:
            raise ValueError("chain label_match must be boolean")
        length = _integer(chain["length"], "chain length")
        indices = _integer_list(chain["occurrence_indices"], "occurrence_indices")
        tokens = _string_list(chain["tokens"], "chain tokens")
        first = _integer(chain["first_occurrence_index"], "first_occurrence_index")
        if (
            length < 2
            or len(indices) != length
            or len(tokens) != length
            or indices != tuple(sorted(indices))
            or len(set(indices)) != length
            or not indices
            or first != indices[0]
            or any(index >= len(token_lookup[document_id]) for index in indices)
            or tokens != tuple(token_lookup[document_id][index] for index in indices)
        ):
            raise ValueError("chain occurrence sequence differs")
        key = (document_order[document_id], first, chain_id)
        if previous is not None and key <= previous:
            raise ValueError("reference chain order differs")
        previous = key
        source_rows = accepted.get((document_id, chain_id), [])
        if len(source_rows) != length or tuple(
            int(row["occurrence_index"]) for row in source_rows
        ) != indices:
            raise ValueError("chain differs from accepted reference occurrences")
        for row in source_rows:
            if (
                row["document_labels"] != chain["document_labels"]
                or row["mapped_label"] != chain["mapped_label"]
                or row["label_match"] != chain["label_match"]
            ):
                raise ValueError("chain metadata differs from accepted occurrences")
        chains.append(chain)
    expected_chain_ids = {key for key, rows in accepted.items() if len(rows) >= 2}
    if identities != expected_chain_ids:
        raise ValueError("reference chain inventory differs from accepted occurrences")
    return tuple(chains)


def _payload_contribution(
    raw: object,
    index: int,
    document_ids: tuple[str, ...],
    topic_ids: tuple[str, ...],
    *,
    allow_singletons: bool = False,
) -> ChainScoreContribution:
    row = _object(
        raw,
        {
            "affinity", "assigned_topic_id", "chain_id", "coverage", "delta",
            "document_id", "first_occurrence_index", "iv_occurrence_count",
            "occurrence_count", "reason", "status",
        },
        f"contributions[{index}]",
    )
    document_id = _nonempty_string(row["document_id"], "contribution document_id")
    chain_id = _nonempty_string(row["chain_id"], "contribution chain_id")
    if document_id not in document_ids:
        raise ValueError("contribution document identity differs")
    first = _integer(row["first_occurrence_index"], "first_occurrence_index")
    count = _integer(row["occurrence_count"], "occurrence_count")
    iv_count = _integer(row["iv_occurrence_count"], "iv_occurrence_count")
    coverage = _finite(row["coverage"], "coverage")
    if count < (1 if allow_singletons else 2) or not 0 <= iv_count <= count or coverage != iv_count / count:
        raise ValueError("contribution coverage arithmetic differs")
    assigned = row["assigned_topic_id"]
    affinity = _optional_finite(row["affinity"], "affinity")
    delta = _optional_finite(row["delta"], "delta")
    status = row["status"]
    reason = row["reason"]
    if status == VALID:
        if (
            reason is not None
            or assigned not in topic_ids
            or affinity is None
            or delta is None
            or coverage < MINIMUM_COVERAGE
        ):
            raise ValueError("valid contribution fields differ")
    elif status == STRUCTURAL_MISSING and reason in CHAIN_MISSING_REASONS:
        if reason in {"ARGMAX_TIE", "ALL_OOV", "LOW_COVERAGE", "ZERO_DENOMINATOR"}:
            if assigned is not None or affinity is not None or delta is not None:
                raise ValueError("unassigned missing contribution carries values")
        elif assigned not in topic_ids or affinity is None or delta is not None:
            raise ValueError("no-comparison contribution fields differ")
        if (
            (reason == "ALL_OOV" and iv_count != 0)
            or (reason == "LOW_COVERAGE" and not 0 < coverage < MINIMUM_COVERAGE)
            or (
                reason
                in {"ZERO_DENOMINATOR", "ARGMAX_TIE", "NO_COMPARISON_CHAIN"}
                and coverage < MINIMUM_COVERAGE
            )
        ):
            raise ValueError("missing contribution reason differs from coverage")
    else:
        raise ValueError("contribution status or reason differs")
    if affinity is not None and not 0.0 <= affinity <= 1.0:
        raise ValueError("chain affinity must be in [0, 1]")
    if delta is not None and not -1.0 <= delta <= 1.0:
        raise ValueError("chain delta must be in [-1, 1]")
    return ChainScoreContribution(
        document_id, chain_id, first, count, iv_count, coverage,
        status, reason, assigned, affinity, delta,  # type: ignore[arg-type]
    )


def _payload_topic(
    raw: object,
    index: int,
    topic_id: str,
    contributions: tuple[ChainScoreContribution, ...],
) -> TopicChainScore:
    row = _object(
        raw, {"reason", "status", "support_count", "topic_id", "value"},
        f"topics[{index}]",
    )
    if row["topic_id"] != topic_id:
        raise ValueError("topic summary identity or order differs")
    values = [
        contribution.delta
        for contribution in contributions
        if contribution.status == VALID and contribution.assigned_topic_id == topic_id
    ]
    count = _integer(row["support_count"], "topic support_count")
    value = _optional_finite(row["value"], "topic value")
    if values:
        expected = math.fsum(values) / len(values)  # type: ignore[arg-type]
        if (row["status"], row["reason"], count, value) != (
            VALID, None, len(values), expected,
        ):
            raise ValueError("valid topic summary differs from contributions")
    elif row["status"] == STRUCTURAL_MISSING and row["reason"] in {
        "NO_ASSIGNED_CHAINS", METHOD_UNAVAILABLE,
    }:
        if count != 0 or value is not None:
            raise ValueError("missing topic summary carries support or value")
    else:
        raise ValueError("missing topic summary fields differ")
    return TopicChainScore(
        topic_id,
        row["status"],  # type: ignore[arg-type]
        row["reason"],  # type: ignore[arg-type]
        value,
        count,
    )


def _documents(
    value: Sequence[tuple[str, Sequence[str]]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("validation_documents must be an ordered sequence")
    result = []
    for raw in value:
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
            raise ValueError("validation document row differs")
        document_id = _nonempty_string(raw[0], "validation document ID")
        tokens = raw[1]
        if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
            raise TypeError("validation document tokens must be a sequence")
        result.append(
            (
                document_id,
                _string_sequence(tokens, "validation tokens", allow_empty=True),
            )
        )
    identifiers = tuple(document_id for document_id, _ in result)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("validation document IDs must be unique")
    return tuple(result)


def _dictionary(
    value: Sequence[tuple[str, str]],
) -> tuple[tuple[tuple[str, str], ...], dict[str, int]]:
    rows = tuple(tuple(row) for row in value)
    if not rows or any(len(row) != 2 for row in rows):
        raise ValueError("Phi dictionary identity rows differ")
    for class_id, token in rows:
        _nonempty_string(class_id, "dictionary class_id")
        _nonempty_string(token, "dictionary token")
    if len(set(rows)) != len(rows) or len({row[0] for row in rows}) != 1:
        raise ValueError("Phi dictionary must be unique and single-modality")
    tokens = tuple(row[1] for row in rows)
    if len(set(tokens)) != len(tokens):
        raise ValueError("Phi dictionary token identities must be unique")
    return rows, {token: index for index, token in enumerate(tokens)}


def _probability_matrix(
    value: object, shape: tuple[int, int], name: str,
    *, allow_zero_columns: tuple[bool, ...] = (),
) -> np.ndarray:
    source = np.asarray(value)
    if source.ndim != 2 or source.dtype.kind not in "iuf" or source.shape != shape:
        raise ValueError(f"{name} matrix shape or type differs")
    result = np.ascontiguousarray(source, dtype=np.float64)
    if not np.isfinite(result).all() or np.any(result < 0.0):
        raise ValueError(f"{name} matrix must be finite and non-negative")
    masses = result.sum(axis=0, dtype=np.float64)
    valid = np.isclose(masses, 1.0, rtol=1e-7, atol=1e-12)
    if allow_zero_columns:
        valid |= (masses == 0.0) & np.asarray(allow_zero_columns, dtype=bool)
    if not valid.all():
        raise ValueError(f"{name} columns must be probability distributions")
    return result


def _identifiers(
    value: Sequence[str], name: str, *, allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an ordered sequence")
    result = tuple(value)
    if (not allow_empty and not result) or any(
        not isinstance(item, str) or not item for item in result
    ) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique non-empty strings")
    return result


def _object(value: object, keys: set[str], name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != keys or any(
        not isinstance(key, str) for key in value
    ):
        raise ValueError(f"{name} object schema differs")
    return value


def _array(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _string_array(
    value: object, name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    result = _unique_string_list(value, name, allow_empty=allow_empty)
    return result


def _unique_string_list(
    value: object, name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    result = _string_list(value, name, allow_empty=allow_empty)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _string_list(
    value: object, name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return _string_sequence(value, name, allow_empty=allow_empty)


def _string_sequence(
    value: Sequence[object], name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    result = tuple(value)
    if (not allow_empty and not result) or any(
        not isinstance(item, str) or not item for item in result
    ):
        raise ValueError(f"{name} must contain non-empty strings")
    return result


def _integer_list(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    result = tuple(value)
    if any(type(item) is not int or item < 0 for item in result):
        raise ValueError(f"{name} must contain non-negative integers")
    return result  # type: ignore[return-value]


def _integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _finite(value: object, name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite float")
    return value


def _optional_finite(value: object, name: str) -> float | None:
    return None if value is None else _finite(value, name)
