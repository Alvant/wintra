"""Fail-closed Phase-B validation perplexity and topic-diversity measurements."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from scipy.spatial.distance import jensenshannon

from .data_protocol import canonical_json_bytes


VALID = "VALID"
STRUCTURAL_MISSING = "STRUCTURAL_MISSING"


@dataclass(frozen=True, slots=True)
class PerplexityDocumentContribution:
    """One canonical document's contribution to validation perplexity."""

    document_id: str
    raw: float
    normalizer: float

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id:
            raise ValueError("document_id must be a non-empty string")
        if not math.isfinite(self.raw) or not math.isfinite(self.normalizer):
            raise ValueError("document contribution must be finite")
        if self.normalizer < 0.0:
            raise ValueError("document contribution normalizer must be non-negative")
        if self.normalizer == 0.0 and self.raw != 0.0:
            raise ValueError("zero-normalizer contribution must have zero raw")
        if self.raw == 0.0:
            object.__setattr__(self, "raw", 0.0)
        if self.normalizer == 0.0:
            object.__setattr__(self, "normalizer", 0.0)

    def to_dict(self) -> dict[str, object]:
        """Return the canonical document contribution payload."""

        return {
            "document_id": self.document_id,
            "normalizer": self.normalizer,
            "raw": self.raw,
        }

    @property
    def canonical_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON used for evidence identity."""

        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True)
class ValidationPerplexityResult:
    """One validation-only native perplexity observation and its coverage."""

    status: str
    reason: str | None
    perplexity: float | None
    raw: float | None
    normalizer: float | None
    zero_words: int | None
    oov_occurrence_count: int
    oov_occurrence_rate: float
    zero_iv_document_ids: tuple[str, ...]
    document_contributions: tuple[PerplexityDocumentContribution, ...] = ()

    def __post_init__(self) -> None:
        for name in ("raw", "normalizer"):
            value = getattr(self, name)
            if (
                self.status == STRUCTURAL_MISSING
                and value is not None
                and not math.isfinite(value)
            ):
                object.__setattr__(self, name, None)
            elif value == 0.0:
                object.__setattr__(self, name, 0.0)
        contributions = tuple(self.document_contributions)
        if any(
            not isinstance(contribution, PerplexityDocumentContribution)
            for contribution in contributions
        ):
            raise TypeError("document_contributions must contain canonical evidence")
        if len({contribution.document_id for contribution in contributions}) != len(
            contributions
        ):
            raise ValueError("document contribution IDs must be unique")
        object.__setattr__(self, "document_contributions", contributions)

    def to_dict(self) -> dict[str, object]:
        """Return the canonical aggregate and per-document evidence payload."""

        return {
            "document_contributions": [
                contribution.to_dict() for contribution in self.document_contributions
            ],
            "normalizer": self.normalizer,
            "oov_occurrence_count": self.oov_occurrence_count,
            "oov_occurrence_rate": self.oov_occurrence_rate,
            "perplexity": self.perplexity,
            "raw": self.raw,
            "reason": self.reason,
            "status": self.status,
            "zero_iv_document_ids": list(self.zero_iv_document_ids),
            "zero_words": self.zero_words,
        }

    @property
    def canonical_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON used for evidence identity."""

        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True, init=False)
class ValidationInferenceResult:
    """Canonical validation Theta and perplexity from one native transform."""

    topic_ids: tuple[str, ...]
    document_ids: tuple[str, ...]
    theta_shape: tuple[int, int]
    theta_bytes: bytes
    perplexity: ValidationPerplexityResult

    def __init__(
        self,
        topic_ids: Sequence[str],
        document_ids: Sequence[str],
        theta: object,
        perplexity: ValidationPerplexityResult,
    ) -> None:
        topics = _topic_ids(topic_ids, "topic_ids")
        documents = _topic_ids(document_ids, "document_ids")
        values = np.asarray(theta)
        if values.shape != (len(topics), len(documents)):
            raise ValueError("validation Theta shape differs from its identities")
        if not np.isfinite(values).all() or np.any(values < 0.0):
            raise ValueError("validation Theta must be finite and non-negative")
        canonical = np.array(values, dtype=np.dtype("<f8"), order="C", copy=True)
        object.__setattr__(self, "topic_ids", topics)
        object.__setattr__(self, "document_ids", documents)
        object.__setattr__(self, "theta_shape", canonical.shape)
        object.__setattr__(self, "theta_bytes", canonical.tobytes(order="C"))
        if not isinstance(perplexity, ValidationPerplexityResult):
            raise TypeError("perplexity must be a ValidationPerplexityResult")
        object.__setattr__(self, "perplexity", perplexity)

    @property
    def theta(self) -> np.ndarray:
        """Return a read-only little-endian view backed by immutable bytes."""

        return np.frombuffer(self.theta_bytes, dtype="<f8").reshape(self.theta_shape)


@dataclass(frozen=True, slots=True)
class TopicDiversityResult:
    """Topic-separation distances over the exact twenty specific topics."""

    status: str
    reason: str | None
    nearest_topic_js_mean: float | None
    nearest_topic_hellinger_mean: float | None
    all_pairs_js_mean: float | None


def infer_validation_quality(
    native_model: object,
    validation_batches: object,
    validation_documents: Mapping[str, Sequence[str]],
    vocabulary: object,
    all_topic_ids: Sequence[str],
    *,
    dictionary: object,
    main_modality: str,
    num_document_passes: int,
    reuse_theta: bool,
    artm_module: object | None = None,
    score_name: str = "validation_perplexity",
    perplexity_mode: str = "legacy",
    scratch_path: str | Path | None = None,
) -> ValidationInferenceResult:
    """Infer canonical validation Theta and perplexity without fitting.

    ``validation_documents`` is an ordered mapping of canonical document IDs to
    their canonical token occurrences.  The occurrences are checked against the
    native batches before they are used for OOV and zero-IV accounting.
    ``iv-only-d186`` transforms a temporary main-modality IV projection and reads
    its score directly from the native master. ``scratch_path`` is an existing
    parent directory for that projection; the default uses the system temp folder.
    """

    if type(num_document_passes) is not int or num_document_passes != 10:
        raise ValueError("num_document_passes must be exactly 10")
    if reuse_theta is not False:
        raise ValueError("reuse_theta must be false for validation scoring")
    if not isinstance(main_modality, str) or not main_modality:
        raise ValueError("main_modality must be a non-empty string")
    if not isinstance(score_name, str) or not score_name:
        raise ValueError("score_name must be a non-empty string")
    if perplexity_mode not in ("legacy", "iv-only-d186"):
        raise ValueError("unsupported validation perplexity mode")
    if (
        getattr(native_model, "num_document_passes", None) != 10
        or getattr(native_model, "reuse_theta", None) is not False
    ):
        raise RuntimeError("native model runtime differs from validation contract")

    document_ids, occurrences, vocabulary_tokens = _canonical_documents(
        validation_documents, vocabulary
    )
    topic_ids = _topic_ids(all_topic_ids, "all_topic_ids")
    artm = import_module("artm") if artm_module is None else artm_module
    dictionary_identity = _validate_dictionary_vocabulary(
        dictionary, vocabulary_tokens, main_modality
    )
    document_counts = _validate_batch_documents(
        validation_batches,
        document_ids,
        occurrences,
        main_modality,
        artm,
    )
    oov_count = sum(
        token not in vocabulary_tokens for tokens in occurrences for token in tokens
    )
    total_count = sum(len(tokens) for tokens in occurrences)
    oov_rate = oov_count / total_count if total_count else 0.0
    zero_iv_ids = tuple(
        document_id
        for document_id, tokens in zip(document_ids, occurrences)
        if not any(token in vocabulary_tokens for token in tokens)
    )

    score = artm.PerplexityScore(  # type: ignore[attr-defined]
        name=score_name,
        dictionary=dictionary,
        class_ids=[main_modality],
    )
    native_model.scores.add(score)  # type: ignore[attr-defined]
    if perplexity_mode == "iv-only-d186":
        class_ids = getattr(native_model, "class_ids", None)
        if not isinstance(class_ids, Mapping) or (
            class_ids and dict(class_ids) != {main_modality: 1.0}
        ):
            raise RuntimeError("native model modality configuration differs from IV contract")
        with TemporaryDirectory(prefix="validation-iv-d186-", dir=scratch_path) as folder:
            for index, reference in enumerate(validation_batches.batches_list):
                message = artm.messages.Batch()
                message.ParseFromString(Path(reference.filename).read_bytes())
                selected = {
                    token_id: token
                    for token_id, (token, modality) in enumerate(
                        zip(message.token, message.class_id)
                    )
                    if modality == main_modality and token in vocabulary_tokens
                }
                remapping = {token_id: offset for offset, token_id in enumerate(selected)}
                del message.token[:]
                message.token.extend(selected.values())
                del message.class_id[:]
                message.class_id.extend([main_modality] * len(selected))
                if not selected and dictionary_identity:
                    # Native BigARTM skips a batch with an empty token table,
                    # even when it contains titled zero-IV documents.
                    message.token.append(dictionary_identity[0][1])
                    message.class_id.append(main_modality)
                del message.transaction_typename[:]
                message.id = str(uuid4())
                for item in message.item:
                    retained = [
                        (remapping[token_id], weight)
                        for token_id, weight in zip(item.token_id, item.token_weight)
                        if token_id in remapping
                    ]
                    del item.token_id[:]
                    del item.token_weight[:]
                    del item.transaction_start_index[:]
                    del item.transaction_typename_id[:]
                    item.token_id.extend(token_id for token_id, _ in retained)
                    item.token_weight.extend(weight for _, weight in retained)
                Path(folder, f"{index:06d}.batch").write_bytes(message.SerializeToString())
            projected_batches = artm.BatchVectorizer(data_path=folder, data_format="batches")
            native_model.class_ids = {main_modality: 1.0}
            theta = _native_theta(
                native_model.transform(projected_batches, theta_matrix_type="dense_theta"),
                topic_ids,
                document_ids,
            )
            master = getattr(native_model, "master", None)
            if master is None:
                master = getattr(native_model, "_master", None)
            try:
                tracker = master.get_score(score_name)
            except Exception as error:
                raise RuntimeError("fresh native validation score is unavailable") from error
    else:
        theta = _native_theta(
            native_model.transform(  # type: ignore[attr-defined]
                validation_batches, theta_matrix_type="dense_theta"
            ),
            topic_ids,
            document_ids,
        )
        tracker = _native_score(native_model, score_name)
    raw = _native_float(tracker, "last_raw", "raw")
    normalizer = _native_float(tracker, "last_normalizer", "normalizer")
    zero_words = _native_zero_words(tracker)
    native_value = _native_float(tracker, "last_value", "value")

    if perplexity_mode == "iv-only-d186":
        iv_count = total_count - oov_count
        if iv_count > 0 and normalizer == 0.0:
            raise RuntimeError("native IV normalizer is zero for positive IV occurrences")
        if math.isfinite(normalizer) and normalizer != iv_count:
            raise RuntimeError("native IV normalizer differs from canonical IV occurrence count")

    if zero_words != 0:
        result = _missing_perplexity(
            "native_perplexity_has_zero_words", raw, normalizer, zero_words,
            oov_count, oov_rate, zero_iv_ids,
        )
        return ValidationInferenceResult(topic_ids, document_ids, theta, result)
    if not math.isfinite(raw) or not math.isfinite(normalizer) or normalizer <= 0.0:
        result = _missing_perplexity(
            "native_perplexity_is_not_finite_positive", raw, normalizer, zero_words,
            oov_count, oov_rate, zero_iv_ids,
        )
        return ValidationInferenceResult(topic_ids, document_ids, theta, result)
    try:
        perplexity = math.exp(-raw / normalizer)
    except OverflowError:
        result = _missing_perplexity(
            "derived_perplexity_is_not_finite_positive", raw, normalizer, zero_words,
            oov_count, oov_rate, zero_iv_ids,
        )
        return ValidationInferenceResult(topic_ids, document_ids, theta, result)
    if not math.isfinite(perplexity) or perplexity <= 0.0:
        result = _missing_perplexity(
            "derived_perplexity_is_not_finite_positive", raw, normalizer, zero_words,
            oov_count, oov_rate, zero_iv_ids,
        )
        return ValidationInferenceResult(topic_ids, document_ids, theta, result)
    if not math.isfinite(native_value) or native_value <= 0.0:
        result = _missing_perplexity(
            "native_perplexity_is_not_finite_positive", raw, normalizer,
            zero_words, oov_count, oov_rate, zero_iv_ids,
        )
        return ValidationInferenceResult(topic_ids, document_ids, theta, result)
    if not math.isclose(native_value, perplexity, rel_tol=1e-7, abs_tol=0.0):
        raise RuntimeError(
            "native perplexity disagrees with raw/normalizer formula: "
            f"native={native_value!r}, derived={perplexity!r}"
        )
    phi = _native_phi(native_model, dictionary_identity, topic_ids, main_modality)
    contributions = _document_contributions(
        document_ids,
        document_counts,
        dictionary_identity,
        phi,
        theta,
    )
    evidence_raw = sum(contribution.raw for contribution in contributions)
    evidence_normalizer = sum(
        contribution.normalizer for contribution in contributions
    )
    if not math.isclose(
        evidence_raw, raw, rel_tol=1e-7, abs_tol=0.0
    ) or not math.isclose(
        evidence_normalizer, normalizer, rel_tol=1e-7, abs_tol=0.0
    ):
        raise RuntimeError(
            "per-document perplexity evidence disagrees with native aggregate: "
            f"raw={evidence_raw!r}/{raw!r}, "
            f"normalizer={evidence_normalizer!r}/{normalizer!r}"
        )
    result = ValidationPerplexityResult(
        VALID, None, perplexity, raw, normalizer, zero_words,
        oov_count, oov_rate, zero_iv_ids, contributions,
    )
    return ValidationInferenceResult(topic_ids, document_ids, theta, result)


def score_validation_perplexity(
    native_model: object,
    validation_batches: object,
    validation_documents: Mapping[str, Sequence[str]],
    vocabulary: object,
    all_topic_ids: Sequence[str],
    *,
    dictionary: object,
    main_modality: str,
    num_document_passes: int,
    reuse_theta: bool,
    artm_module: object | None = None,
    score_name: str = "validation_perplexity",
    perplexity_mode: str = "legacy",
    scratch_path: str | Path | None = None,
) -> ValidationPerplexityResult:
    """Score validation perplexity through the shared single-transform path."""

    return infer_validation_quality(
        native_model,
        validation_batches,
        validation_documents,
        vocabulary,
        all_topic_ids,
        dictionary=dictionary,
        main_modality=main_modality,
        num_document_passes=num_document_passes,
        reuse_theta=reuse_theta,
        artm_module=artm_module,
        score_name=score_name,
        perplexity_mode=perplexity_mode,
        scratch_path=scratch_path,
    ).perplexity


def score_topic_diversity(
    phi: object,
    all_topic_ids: Sequence[str],
    specific_topic_ids: Sequence[str],
) -> TopicDiversityResult:
    """Measure nearest-topic and all-pair separation for exact specific IDs."""

    all_ids = _topic_ids(all_topic_ids, "all_topic_ids")
    specific_ids = _topic_ids(specific_topic_ids, "specific_topic_ids")
    if len(specific_ids) != 20:
        raise ValueError("specific_topic_ids must contain exactly 20 IDs")
    if not set(specific_ids).issubset(all_ids):
        raise ValueError("specific_topic_ids must be a subset of all_topic_ids")
    values = np.asarray(phi, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(all_ids):
        raise ValueError("Phi shape differs from all_topic_ids")
    indices = [all_ids.index(topic_id) for topic_id in specific_ids]
    selected = values[:, indices]
    if not np.isfinite(selected).all() or np.any(selected < 0.0):
        return _missing_diversity("specific_phi_is_not_finite_nonnegative")
    masses = selected.sum(axis=0)
    if not np.isfinite(masses).all() or np.any(masses <= 0.0):
        return _missing_diversity("specific_phi_has_nonpositive_mass")
    normalized = selected / masses

    pair_js: list[float] = []
    pair_hellinger: list[float] = []
    for left in range(len(specific_ids) - 1):
        for right in range(left + 1, len(specific_ids)):
            js = float(jensenshannon(normalized[:, left], normalized[:, right]))
            hellinger = float(
                np.linalg.norm(
                    np.sqrt(normalized[:, left]) - np.sqrt(normalized[:, right])
                ) / math.sqrt(2.0)
            )
            if not math.isfinite(js) or not math.isfinite(hellinger):
                return _missing_diversity("specific_topic_distance_is_not_finite")
            pair_js.append(js)
            pair_hellinger.append(hellinger)
    nearest_js = [
        min(pair_js[_pair_index(index, other)] for other in range(20) if other != index)
        for index in range(20)
    ]
    nearest_hellinger = [
        min(
            pair_hellinger[_pair_index(index, other)]
            for other in range(20)
            if other != index
        )
        for index in range(20)
    ]
    return TopicDiversityResult(
        VALID,
        None,
        float(np.mean(nearest_js)),
        float(np.mean(nearest_hellinger)),
        float(np.mean(pair_js)),
    )


def _pair_index(first: int, second: int) -> int:
    """Return the compact upper-triangle index for two distinct topic indices."""

    left, right = sorted((first, second))
    return 19 * left - left * (left - 1) // 2 + right - left - 1


def _canonical_documents(
    documents: Mapping[str, Sequence[str]], vocabulary: object,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...], frozenset[str]]:
    if not isinstance(documents, Mapping):
        raise TypeError("validation_documents must be a mapping")
    document_ids: list[str] = []
    occurrences: list[tuple[str, ...]] = []
    for document_id, tokens in documents.items():
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("validation document IDs must be non-empty strings")
        if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
            raise TypeError("validation document tokens must be a sequence")
        canonical_tokens = tuple(tokens)
        if any(not isinstance(token, str) or not token for token in canonical_tokens):
            raise ValueError("validation token occurrences must be non-empty strings")
        document_ids.append(document_id)
        occurrences.append(canonical_tokens)
    token_source = getattr(vocabulary, "tokens", vocabulary)
    if isinstance(token_source, (str, bytes)) or not isinstance(token_source, Sequence):
        raise TypeError("vocabulary must expose a token sequence")
    tokens = tuple(token_source)
    if any(not isinstance(token, str) or not token for token in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("vocabulary tokens must be unique non-empty strings")
    return tuple(document_ids), tuple(occurrences), frozenset(tokens)


def _validate_dictionary_vocabulary(
    dictionary: object,
    vocabulary_tokens: frozenset[str],
    main_modality: str,
) -> tuple[tuple[str, str], ...]:
    try:
        frame = dictionary.save_dataframe()  # type: ignore[attr-defined]
        dictionary_tokens = tuple(
            frame.loc[frame["class_id"] == main_modality, "token"].tolist()
        )
    except Exception as error:
        raise RuntimeError("native dictionary vocabulary is unavailable") from error
    if any(not isinstance(token, str) or not token for token in dictionary_tokens):
        raise RuntimeError("native dictionary contains invalid tokens")
    if len(set(dictionary_tokens)) != len(dictionary_tokens):
        raise RuntimeError("native dictionary contains duplicate main-modality tokens")
    if frozenset(dictionary_tokens) != vocabulary_tokens:
        raise RuntimeError("canonical vocabulary differs from native dictionary")
    return tuple((main_modality, token) for token in dictionary_tokens)


def _validate_batch_documents(
    validation_batches: object,
    document_ids: tuple[str, ...],
    occurrences: tuple[tuple[str, ...], ...],
    main_modality: str,
    artm: object,
) -> tuple[Counter[str], ...]:
    batch_references = getattr(validation_batches, "batches_list", None)
    if isinstance(batch_references, (str, bytes)) or not isinstance(
        batch_references, Sequence
    ):
        raise RuntimeError("validation batches do not expose a batch-file sequence")
    message_type = getattr(getattr(artm, "messages", None), "Batch", None)
    if not callable(message_type):
        raise RuntimeError("BigARTM batch message parser is unavailable")

    actual_documents: dict[str, Counter[str]] = {}
    for batch_reference in batch_references:
        filename = getattr(batch_reference, "filename", None)
        if not isinstance(filename, str) or not filename:
            raise RuntimeError("validation batch reference has no filename")
        message = message_type()
        try:
            message.ParseFromString(Path(filename).read_bytes())
        except Exception as error:
            raise RuntimeError("validation batch evidence is unreadable") from error
        tokens = tuple(message.token)
        class_ids = tuple(message.class_id)
        if len(tokens) != len(class_ids):
            raise RuntimeError("validation batch token metadata is malformed")
        for item in message.item:
            document_id = item.title
            if not isinstance(document_id, str) or not document_id:
                raise RuntimeError("validation batch document ID is invalid")
            if document_id in actual_documents:
                raise RuntimeError("validation batches contain duplicate document IDs")
            token_ids = tuple(item.token_id)
            token_weights = tuple(item.token_weight)
            if len(token_ids) != len(token_weights):
                raise RuntimeError("validation batch item token evidence is malformed")
            counts: Counter[str] = Counter()
            for token_id, token_weight in zip(token_ids, token_weights):
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise RuntimeError("validation batch token ID is invalid")
                if token_id < 0 or token_id >= len(tokens):
                    raise RuntimeError("validation batch token ID is out of range")
                if class_ids[token_id] != main_modality:
                    continue
                weight = float(token_weight)
                if not math.isfinite(weight) or weight <= 0.0 or not weight.is_integer():
                    raise RuntimeError(
                        "validation batch token multiplicity is not a positive integer"
                    )
                counts[tokens[token_id]] += int(weight)
            actual_documents[document_id] = counts

    expected_documents = {
        document_id: Counter(tokens)
        for document_id, tokens in zip(document_ids, occurrences)
    }
    if len(actual_documents) != len(document_ids) or set(actual_documents) != set(
        document_ids
    ):
        raise RuntimeError("canonical document IDs differ from validation batches")
    for document_id in document_ids:
        if actual_documents[document_id] != expected_documents[document_id]:
            raise RuntimeError(
                "canonical token occurrences differ from validation batches: "
                f"document_id={document_id!r}"
            )
    return tuple(actual_documents[document_id] for document_id in document_ids)


def _native_theta(
    frame: object,
    topic_ids: tuple[str, ...],
    document_ids: tuple[str, ...],
) -> np.ndarray:
    """Return dense Theta in canonical topic/document order."""

    try:
        observed_topics = tuple(str(topic_id) for topic_id in frame.index)
        observed_documents = tuple(str(document_id) for document_id in frame.columns)
        if (
            len(observed_topics) != len(topic_ids)
            or set(observed_topics) != set(topic_ids)
        ):
            raise RuntimeError("native Theta topic IDs differ from validation contract")
        if (
            len(observed_documents) != len(document_ids)
            or set(observed_documents) != set(document_ids)
        ):
            raise RuntimeError("native Theta document IDs differ from validation contract")
        values = np.asarray(
            frame.loc[list(topic_ids), list(document_ids)], dtype=np.float64
        )
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError("native dense Theta is unavailable") from error
    if values.shape != (len(topic_ids), len(document_ids)):
        raise RuntimeError("native dense Theta shape differs from validation contract")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise RuntimeError("native dense Theta must be finite and non-negative")
    return values


def _native_phi(
    native_model: object,
    dictionary_identity: tuple[tuple[str, str], ...],
    topic_ids: tuple[str, ...],
    main_modality: str,
) -> np.ndarray:
    """Return main-modality Phi in canonical dictionary/topic order."""

    try:
        frame = native_model.get_phi(  # type: ignore[attr-defined]
            topic_names=list(topic_ids), class_ids=[main_modality]
        )
        observed_identity = tuple(
            (str(modality), str(token)) for modality, token in frame.index
        )
        observed_topics = tuple(str(topic_id) for topic_id in frame.columns)
        if (
            len(observed_identity) != len(dictionary_identity)
            or set(observed_identity) != set(dictionary_identity)
        ):
            raise RuntimeError(
                "native Phi dictionary identity differs from validation contract"
            )
        if observed_topics != topic_ids:
            raise RuntimeError("native Phi topic IDs differ from validation contract")
        values = np.asarray(
            frame.loc[list(dictionary_identity), list(topic_ids)], dtype=np.float64
        )
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError("native main-modality Phi is unavailable") from error
    if values.shape != (len(dictionary_identity), len(topic_ids)):
        raise RuntimeError("native Phi shape differs from validation contract")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise RuntimeError("native Phi must be finite and non-negative")
    return values


def _document_contributions(
    document_ids: tuple[str, ...],
    document_counts: tuple[Counter[str], ...],
    dictionary_identity: tuple[tuple[str, str], ...],
    phi: np.ndarray,
    theta: np.ndarray,
) -> tuple[PerplexityDocumentContribution, ...]:
    """Calculate canonical raw and normalizer evidence from native matrices."""

    if phi.shape[0] != len(dictionary_identity):
        raise RuntimeError("native Phi vocabulary differs from validation contract")
    token_indices: dict[str, list[int]] = {}
    for token_index, (_, token) in enumerate(dictionary_identity):
        token_indices.setdefault(token, []).append(token_index)
    contributions: list[PerplexityDocumentContribution] = []
    for document_index, (document_id, counts) in enumerate(
        zip(document_ids, document_counts)
    ):
        raw = 0.0
        normalizer = 0.0
        weighted_indices = sorted(
            (token_index, token, weight)
            for token, weight in counts.items()
            if weight != 0
            for token_index in token_indices.get(token, ())
        )
        for token_index, token, weight in weighted_indices:
            probability = float(phi[token_index] @ theta[:, document_index])
            if not math.isfinite(probability) or probability <= 0.0:
                raise RuntimeError(
                    "modeled validation token probability is not finite positive: "
                    f"document_id={document_id!r}, token={token!r}"
                )
            raw += weight * math.log(probability)
            normalizer += weight
        if not math.isfinite(raw) or not math.isfinite(normalizer):
            raise RuntimeError("document perplexity evidence is not finite")
        contributions.append(
            PerplexityDocumentContribution(document_id, raw, normalizer)
        )
    return tuple(contributions)


def _native_score(native_model: object, score_name: str) -> object:
    """Read the score from the tracker or direct native score boundary."""

    try:
        return native_model.score_tracker[score_name]  # type: ignore[attr-defined]
    except KeyError:
        master = getattr(native_model, "master", None)
        if master is None:
            master = getattr(native_model, "_master", None)
        if master is None:
            raise RuntimeError("native validation score is unavailable") from None
        try:
            return master.get_score(score_name)
        except Exception as error:
            raise RuntimeError("native validation score is unavailable") from error


def _native_float(tracker: object, *names: str) -> float:
    value = next(
        (getattr(tracker, name) for name in names if hasattr(tracker, name)), None
    )
    if isinstance(value, bool):
        raise RuntimeError(f"native score tracker {names[0]} is invalid")
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"native score tracker {names[0]} is invalid") from error


def _native_zero_words(tracker: object) -> int:
    value = next(
        (
            getattr(tracker, name)
            for name in (
                "last_zero_words",
                "last_zero_tokens",
                "zero_words",
                "zero_tokens",
            )
            if hasattr(tracker, name)
        ),
        None,
    )
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise RuntimeError("native score tracker last_zero_words is invalid")
    return int(value)


def _missing_perplexity(
    reason: str, raw: float, normalizer: float, zero_words: int,
    oov_count: int, oov_rate: float, zero_iv_ids: tuple[str, ...],
) -> ValidationPerplexityResult:
    return ValidationPerplexityResult(
        STRUCTURAL_MISSING, reason, None, raw, normalizer, zero_words,
        oov_count, oov_rate, zero_iv_ids, (),
    )


def _missing_diversity(reason: str) -> TopicDiversityResult:
    return TopicDiversityResult(STRUCTURAL_MISSING, reason, None, None, None)


def _topic_ids(topic_ids: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(topic_ids, (str, bytes)) or not isinstance(topic_ids, Sequence):
        raise TypeError(f"{label} must be a sequence")
    normalized = tuple(topic_ids)
    if any(not isinstance(topic_id, str) or not topic_id for topic_id in normalized):
        raise ValueError(f"{label} must contain non-empty strings")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{label} must be unique")
    return normalized
