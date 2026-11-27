"""Outcome-independent minimum-KL scores against accepted reference topics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import math
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .data_protocol import canonical_json_bytes
from .reference_chains import METHOD_UNAVAILABLE, SUCCEEDED, TIE_TOLERANCE
if TYPE_CHECKING:
    from .topic_phi_regularizers import PhiBank


MIN_KL_SCORE_SCHEMA = "intracoh-min-kl-score-1"
ACCEPTED_GOOD_ROLE = "accepted-good"
SMOOTHING_EPSILON = 1e-6
VALID = "VALID"
STRUCTURAL_MISSING = "STRUCTURAL_MISSING"


@dataclass(frozen=True, slots=True)
class MinKLTopicScore:
    """Minimum reference KL and deterministic ties for one specific topic."""

    candidate_topic_id: str
    status: str
    reason: str | None
    min_kl: float | None
    tied_reference_topic_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tied_reference_topic_ids", tuple(self.tied_reference_topic_ids)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_topic_id": self.candidate_topic_id,
            "min_kl": self.min_kl,
            "reason": self.reason,
            "status": self.status,
            "tied_reference_topic_ids": list(self.tied_reference_topic_ids),
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True)
class MinKLScoreResult:
    """Canonical minimum-KL score payload for one candidate/reference pair."""

    schema_version: str
    dataset: str
    reference_branch: str
    reference_method_status: str
    reference_method_reason: str | None
    status: str
    reason: str | None
    reference_bank_role: str
    smoothing_epsilon: float
    tie_tolerance: float
    logarithm: str
    main_modality: str
    vocabulary_size: int
    candidate_dictionary_identity: tuple[tuple[str, str], ...]
    candidate_phi_sha256: str
    candidate_topic_ids: tuple[str, ...]
    specific_topic_ids: tuple[str, ...]
    reference_dictionary_identity: tuple[tuple[str, str], ...] | None
    accepted_good_bank_sha256: str | None
    reference_topic_ids: tuple[str, ...]
    topics: tuple[MinKLTopicScore, ...]
    valid_topic_count: int
    topic_denominator: int
    model_mean_negative_min_kl: float | None

    def __post_init__(self) -> None:
        for name in ("candidate_topic_ids", "specific_topic_ids", "reference_topic_ids", "topics"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(
            self,
            "candidate_dictionary_identity",
            tuple(tuple(row) for row in self.candidate_dictionary_identity),
        )
        if self.reference_dictionary_identity is not None:
            object.__setattr__(
                self,
                "reference_dictionary_identity",
                tuple(tuple(row) for row in self.reference_dictionary_identity),
            )
        if any(type(row) is not MinKLTopicScore for row in self.topics):
            raise TypeError("topics must contain MinKLTopicScore values")

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted_good_bank_sha256": self.accepted_good_bank_sha256,
            "candidate_dictionary_identity": _identity_payload(
                self.candidate_dictionary_identity
            ),
            "candidate_phi_sha256": self.candidate_phi_sha256,
            "candidate_topic_ids": list(self.candidate_topic_ids),
            "dataset": self.dataset,
            "logarithm": self.logarithm,
            "main_modality": self.main_modality,
            "model_mean_negative_min_kl": self.model_mean_negative_min_kl,
            "reason": self.reason,
            "reference_bank_role": self.reference_bank_role,
            "reference_branch": self.reference_branch,
            "reference_dictionary_identity": (
                None
                if self.reference_dictionary_identity is None
                else _identity_payload(self.reference_dictionary_identity)
            ),
            "reference_method_reason": self.reference_method_reason,
            "reference_method_status": self.reference_method_status,
            "reference_topic_ids": list(self.reference_topic_ids),
            "schema_version": self.schema_version,
            "smoothing_epsilon": self.smoothing_epsilon,
            "specific_topic_ids": list(self.specific_topic_ids),
            "status": self.status,
            "tie_tolerance": self.tie_tolerance,
            "topic_denominator": self.topic_denominator,
            "topics": [row.to_dict() for row in self.topics],
            "valid_topic_count": self.valid_topic_count,
            "vocabulary_size": self.vocabulary_size,
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


def score_min_kl(
    *,
    dataset: str,
    reference_branch: str,
    reference_method_status: str,
    reference_method_reason: str | None,
    candidate_phi: object,
    candidate_dictionary_identity: Sequence[tuple[str, str]],
    candidate_topic_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
    accepted_good_bank: PhiBank | None,
) -> MinKLScoreResult:
    """Score each exact specific candidate topic against accepted-good reference Phi."""

    dataset_id = _nonempty_string(dataset, "dataset")
    branch = _branch(reference_branch)
    identity, main_modality = _dictionary_identity(candidate_dictionary_identity)
    candidate_topics = _topic_ids(candidate_topic_ids, "candidate_topic_ids")
    specific_topics = _topic_ids(specific_topic_ids, "specific_topic_ids")
    if len(specific_topics) != 20 or not set(specific_topics).issubset(candidate_topics):
        raise ValueError("specific_topic_ids must be exactly 20 candidate topic IDs")
    candidate_source_values = _phi_values(
        candidate_phi,
        (len(identity), len(candidate_topics)),
        "candidate Phi",
        identity,
        candidate_topics,
    )
    candidate_sha256 = _phi_sha256(
        identity, main_modality, candidate_topics, candidate_source_values
    )
    candidate_values = _normalized_probability_columns(candidate_source_values)
    status, method_reason = _method_state(
        reference_method_status, reference_method_reason
    )

    if status == METHOD_UNAVAILABLE:
        if accepted_good_bank is not None:
            raise ValueError("METHOD_UNAVAILABLE reference must not provide a Phi bank")
        return _unavailable_result(
            dataset_id,
            branch,
            method_reason,
            identity,
            main_modality,
            candidate_sha256,
            candidate_topics,
            specific_topics,
        )

    bank = _validated_bank(accepted_good_bank, identity, main_modality)
    reference_values = _normalized_probability_columns(_bank_values(bank))
    reference_topics = bank.topic_ids
    rows = tuple(candidate_topics.index(topic_id) for topic_id in specific_topics)
    topic_rows = tuple(
        _topic_score(topic_id, candidate_values[:, row], reference_values, reference_topics)
        for topic_id, row in zip(specific_topics, rows, strict=True)
    )
    mean = -math.fsum(
        row.min_kl for row in topic_rows if row.min_kl is not None
    ) / len(topic_rows)
    return MinKLScoreResult(
        MIN_KL_SCORE_SCHEMA,
        dataset_id,
        branch,
        status,
        method_reason,
        VALID,
        None,
        ACCEPTED_GOOD_ROLE,
        SMOOTHING_EPSILON,
        TIE_TOLERANCE,
        "natural",
        main_modality,
        len(identity),
        identity,
        candidate_sha256,
        candidate_topics,
        specific_topics,
        bank.dictionary_identity,
        bank.canonical_sha256,
        reference_topics,
        topic_rows,
        len(topic_rows),
        len(specific_topics),
        0.0 if mean == 0.0 else mean,
    )


def validate_min_kl_score_payload(
    value: Mapping[str, object],
    *,
    expected_dataset: str,
    expected_reference_branch: str,
    expected_reference_method_status: str,
    expected_reference_method_reason: str | None,
    expected_candidate_phi: object,
    expected_candidate_dictionary_identity: Sequence[tuple[str, str]],
    expected_candidate_topic_ids: Sequence[str],
    expected_specific_topic_ids: Sequence[str],
    expected_accepted_good_bank: PhiBank | None,
) -> MinKLScoreResult:
    """Independently validate a closed MIN_KL_SCORE payload against its sources."""

    _payload_schema(value)
    expected = score_min_kl(
        dataset=expected_dataset,
        reference_branch=expected_reference_branch,
        reference_method_status=expected_reference_method_status,
        reference_method_reason=expected_reference_method_reason,
        candidate_phi=expected_candidate_phi,
        candidate_dictionary_identity=expected_candidate_dictionary_identity,
        candidate_topic_ids=expected_candidate_topic_ids,
        specific_topic_ids=expected_specific_topic_ids,
        accepted_good_bank=expected_accepted_good_bank,
    )
    if not _canonical_payload_equal(value, expected.to_dict()):
        raise ValueError("min-KL payload differs from canonical source-bound result")
    return expected


def _unavailable_result(
    dataset: str,
    branch: str,
    reason: str | None,
    identity: tuple[tuple[str, str], ...],
    main_modality: str,
    candidate_sha256: str,
    candidate_topics: tuple[str, ...],
    specific_topics: tuple[str, ...],
) -> MinKLScoreResult:
    if reason is None:
        raise AssertionError("METHOD_UNAVAILABLE reason was not validated")
    topics = tuple(
        MinKLTopicScore(topic_id, STRUCTURAL_MISSING, METHOD_UNAVAILABLE, None, ())
        for topic_id in specific_topics
    )
    return MinKLScoreResult(
        MIN_KL_SCORE_SCHEMA,
        dataset,
        branch,
        METHOD_UNAVAILABLE,
        reason,
        METHOD_UNAVAILABLE,
        reason,
        ACCEPTED_GOOD_ROLE,
        SMOOTHING_EPSILON,
        TIE_TOLERANCE,
        "natural",
        main_modality,
        len(identity),
        identity,
        candidate_sha256,
        candidate_topics,
        specific_topics,
        None,
        None,
        (),
        topics,
        0,
        len(specific_topics),
        None,
    )


def _topic_score(
    topic_id: str,
    candidate: np.ndarray,
    references: np.ndarray,
    reference_topic_ids: tuple[str, ...],
) -> MinKLTopicScore:
    candidate_delta = _smooth(candidate)
    values = tuple(
        _kl(candidate_delta, _smooth(references[:, index]))
        for index in range(references.shape[1])
    )
    minimum = min(values)
    tied = tuple(
        sorted(
            reference_topic_id
            for reference_topic_id, value in zip(
                reference_topic_ids, values, strict=True
            )
            if value - minimum <= TIE_TOLERANCE
        )
    )
    return MinKLTopicScore(topic_id, VALID, None, minimum, tied)


def _smooth(values: np.ndarray) -> np.ndarray:
    return (1.0 - SMOOTHING_EPSILON) * values + SMOOTHING_EPSILON / len(values)


def _kl(candidate: np.ndarray, reference: np.ndarray) -> float:
    value = float(np.sum(candidate * np.log(candidate / reference), dtype=np.float64))
    if not math.isfinite(value) or value < 0.0:
        if value < 0.0 and value >= -TIE_TOLERANCE:
            return 0.0
        raise ValueError("minimum-KL computation produced an invalid value")
    return 0.0 if value == 0.0 else value


def _validated_bank(
    bank: PhiBank | None,
    identity: tuple[tuple[str, str], ...],
    main_modality: str,
) -> PhiBank:
    from .topic_phi_regularizers import PhiBank

    if type(bank) is not PhiBank:
        raise TypeError("SUCCEEDED reference requires a PhiBank")
    if not bank.topic_ids:
        raise ValueError("accepted-good Phi bank must be non-empty")
    if bank.dictionary_identity != identity or bank.main_modality != main_modality:
        raise ValueError("accepted-good Phi bank differs from candidate vocabulary")
    values = _bank_values(bank)
    expected_sha256 = _phi_sha256(
        bank.dictionary_identity, bank.main_modality, bank.topic_ids, values
    )
    if type(bank.canonical_sha256) is not str or bank.canonical_sha256 != expected_sha256:
        raise ValueError("accepted-good Phi bank identity is invalid")
    return bank


def _bank_values(bank: PhiBank) -> np.ndarray:
    values = np.asarray(bank.values, dtype=np.float64)
    if values.shape != (len(bank.dictionary_identity), len(bank.topic_ids)):
        raise ValueError("accepted-good Phi bank shape differs from its identities")
    _probabilities(values, "accepted-good Phi bank")
    return values


def _phi_values(
    value: object,
    shape: tuple[int, int],
    label: str,
    identity: tuple[tuple[str, str], ...],
    topic_ids: tuple[str, ...],
) -> np.ndarray:
    if isinstance(value, pd.DataFrame):
        observed_identity = tuple(value.index)
        if observed_identity != identity or tuple(value.columns) != topic_ids:
            raise ValueError("candidate Phi frame identities differ from supplied identities")
    try:
        source = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a numeric matrix") from error
    if source.ndim != 2 or source.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a two-dimensional real numeric matrix")
    if source.shape != shape:
        raise ValueError(f"{label} shape differs from ordered identities")
    matrix = np.ascontiguousarray(source, dtype=np.float64)
    _probabilities(matrix, label)
    return matrix


def _probabilities(values: np.ndarray, label: str) -> None:
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError(f"{label} values must be finite and non-negative")
    if np.any(np.abs(values.sum(axis=0, dtype=np.float64) - 1.0) > 1e-6):
        raise ValueError(f"{label} columns must be normalized")


def _normalized_probability_columns(values: np.ndarray) -> np.ndarray:
    return values / values.sum(axis=0, dtype=np.float64)


def _phi_sha256(
    identity: tuple[tuple[str, str], ...],
    main_modality: str,
    topic_ids: tuple[str, ...],
    values: np.ndarray,
) -> str:
    payload = {
        "dictionary_identity": _identity_payload(identity),
        "main_modality": main_modality,
        "topic_ids": list(topic_ids),
    }
    bytes_value = np.asarray(values, dtype="<f8", order="C").tobytes(order="C")
    return sha256(canonical_json_bytes(payload) + b"\n" + bytes_value).hexdigest()


def _method_state(status: str, reason: str | None) -> tuple[str, str | None]:
    if status == SUCCEEDED:
        if reason is not None:
            raise ValueError("SUCCEEDED reference must not have a reason")
        return status, None
    if status == METHOD_UNAVAILABLE:
        return status, _nonempty_string(reason, "METHOD_UNAVAILABLE reason")
    raise ValueError("reference method status is unsupported")


def _branch(value: str) -> str:
    if value not in ("global", "per-label"):
        raise ValueError("reference_branch must be global or per-label")
    return value


def _dictionary_identity(
    value: Sequence[tuple[str, str]],
) -> tuple[tuple[tuple[str, str], ...], str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError("candidate_dictionary_identity must be non-empty and ordered")
    identity = tuple(value)
    if any(
        not isinstance(row, tuple)
        or len(row) != 2
        or not isinstance(row[0], str)
        or not isinstance(row[1], str)
        or not row[1]
        for row in identity
    ):
        raise ValueError("dictionary identity rows must be exact (class_id, token) tuples")
    modalities = {row[0] for row in identity}
    if len(modalities) != 1:
        raise ValueError("candidate dictionary must contain one main modality")
    main_modality = next(iter(modalities))
    if not main_modality.startswith("@") or any(char.isspace() for char in main_modality):
        raise ValueError("main modality must be one VW modality name")
    if len(set(identity)) != len(identity):
        raise ValueError("candidate dictionary identity contains duplicate rows")
    return identity, main_modality


def _topic_ids(value: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be an ordered sequence")
    ids = tuple(value)
    if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError(f"{label} must contain non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label} contains duplicates")
    return ids


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _identity_payload(
    identity: Sequence[tuple[str, str]],
) -> list[dict[str, str]]:
    return [{"class_id": class_id, "token": token} for class_id, token in identity]


def _payload_schema(value: Mapping[str, object]) -> None:
    root = _object(value, _RESULT_FIELDS, "min-KL payload")
    _identity_schema(root["candidate_dictionary_identity"], "candidate dictionary")
    if root["reference_dictionary_identity"] is not None:
        _identity_schema(root["reference_dictionary_identity"], "reference dictionary")
    for field in (
        "candidate_topic_ids",
        "specific_topic_ids",
        "reference_topic_ids",
    ):
        _string_list(root[field], field)
    topics = _array(root["topics"], "topics")
    for index, raw in enumerate(topics):
        topic = _object(raw, _TOPIC_FIELDS, f"topics[{index}]")
        _nonempty_string(topic["candidate_topic_id"], "candidate topic ID")
        _nonempty_string(topic["status"], "topic status")
        if topic["reason"] is not None:
            _nonempty_string(topic["reason"], "topic reason")
        if topic["min_kl"] is not None:
            _finite_number(topic["min_kl"], "topic minimum KL")
        _string_list(topic["tied_reference_topic_ids"], "tied reference topic IDs")
    for field in ("smoothing_epsilon", "tie_tolerance"):
        _finite_number(root[field], field)
    for field in ("vocabulary_size", "valid_topic_count", "topic_denominator"):
        if isinstance(root[field], bool) or not isinstance(root[field], int):
            raise ValueError(f"{field} must be an integer")
    if root["model_mean_negative_min_kl"] is not None:
        _finite_number(root["model_mean_negative_min_kl"], "model mean")


_RESULT_FIELDS = frozenset(
    {
        "accepted_good_bank_sha256",
        "candidate_dictionary_identity",
        "candidate_phi_sha256",
        "candidate_topic_ids",
        "dataset",
        "logarithm",
        "main_modality",
        "model_mean_negative_min_kl",
        "reason",
        "reference_bank_role",
        "reference_branch",
        "reference_dictionary_identity",
        "reference_method_reason",
        "reference_method_status",
        "reference_topic_ids",
        "schema_version",
        "smoothing_epsilon",
        "specific_topic_ids",
        "status",
        "tie_tolerance",
        "topic_denominator",
        "topics",
        "valid_topic_count",
        "vocabulary_size",
    }
)
_TOPIC_FIELDS = frozenset(
    {
        "candidate_topic_id",
        "min_kl",
        "reason",
        "status",
        "tied_reference_topic_ids",
    }
)
_IDENTITY_FIELDS = frozenset({"class_id", "token"})


def _object(value: object, fields: frozenset[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{label} schema differs")
    return value


def _array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _string_list(value: object, label: str) -> None:
    if any(not isinstance(item, str) or not item for item in _array(value, label)):
        raise ValueError(f"{label} must contain strings")


def _identity_schema(value: object, label: str) -> None:
    for row in _array(value, label):
        identity = _object(row, _IDENTITY_FIELDS, label)
        _nonempty_string(identity["class_id"], "dictionary class ID")
        _nonempty_string(identity["token"], "dictionary token")


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _canonical_payload_equal(value: object, expected: object) -> bool:
    if isinstance(expected, Mapping):
        return isinstance(value, Mapping) and set(value) == set(expected) and all(
            _canonical_payload_equal(value[key], expected[key]) for key in expected
        )
    if type(expected) is list:
        return type(value) is list and len(value) == len(expected) and all(
            _canonical_payload_equal(item, expected_item)
            for item, expected_item in zip(value, expected, strict=True)
        )
    if type(expected) is float:
        return (
            type(value) is float
            and value == expected
            and (expected != 0.0 or math.copysign(1.0, value) == 1.0)
        )
    if type(expected) is int:
        return type(value) is int and value == expected
    return value == expected
