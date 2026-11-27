"""Deterministic data contracts shared by Intracoh 2.0 datasets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Collection, Iterable, Mapping, Sequence

from sklearn.model_selection import StratifiedShuffleSplit


DEFAULT_SEED = 20_260_824
DEFAULT_HELDOUT_SEED = 20_260_825
DEFAULT_MIN_DF = 5
DEFAULT_MAX_DF = 0.9
WIKIREF_MIN_DF = 2
WIKIREF_MAX_DF = 0.9
SPLIT_NAMES = ("fit", "calibration", "validation")


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Ordered document identifiers and label counts for three data splits.

    Parameters
    ----------
    fit_ids, calibration_ids, validation_ids
        Lexicographically ordered, mutually disjoint document identifiers.
    label_counts
        Per-split counts for every label present in the input documents.
    """

    fit_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    label_counts: Mapping[str, Mapping[str, int]]

    @property
    def ids_by_split(self) -> Mapping[str, tuple[str, ...]]:
        """Return ordered identifiers keyed by their modeling split."""

        return {
            "fit": self.fit_ids,
            "calibration": self.calibration_ids,
            "validation": self.validation_ids,
        }


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """A train-only vocabulary in Unicode code-point order."""

    tokens: tuple[str, ...]
    document_frequencies: Mapping[str, int]
    min_df: int
    max_df: float | int
    checksum: str


@dataclass(frozen=True, slots=True)
class Manifest:
    """An immutable canonical serialization and SHA-256 digest."""

    content: Mapping[str, object]
    canonical_bytes: bytes
    checksum: str


@dataclass(frozen=True, slots=True)
class OccurrenceOffset:
    """Modeling position with optional raw-text character offsets.

    Parameters
    ----------
    occurrence_index
        Zero-based index in the canonical modeling-token sequence.
    raw_start, raw_end
        Zero-based half-open raw character offsets, or ``None`` when the source
        format cannot provide raw offsets.
    """

    occurrence_index: int
    raw_start: int | None = None
    raw_end: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.occurrence_index, bool)
            or not isinstance(self.occurrence_index, int)
            or self.occurrence_index < 0
        ):
            raise ValueError("occurrence_index must be zero-based and non-negative")
        if (self.raw_start is None) != (self.raw_end is None):
            raise ValueError("raw_start and raw_end must both be present or both be null")
        if self.raw_start is not None:
            if (
                isinstance(self.raw_start, bool)
                or isinstance(self.raw_end, bool)
                or not isinstance(self.raw_start, int)
                or not isinstance(self.raw_end, int)
                or self.raw_start < 0
                or self.raw_end < self.raw_start
            ):
                raise ValueError("raw offsets must be a non-negative half-open interval")


def iterative_multilabel_split(
    labels_by_id: Mapping[str, Collection[str]],
    *,
    seed: int = DEFAULT_SEED,
    heldout_seed: int = DEFAULT_HELDOUT_SEED,
) -> SplitResult:
    """Split multilabel documents 60/20/20 by iterative label balancing.

    The input identifiers and labels are sorted before two iterative-
    stratification stages: 60/40, then the held-out 40% is split 20/20.

    Parameters
    ----------
    labels_by_id
        Stable document identifiers mapped to their complete label sets.
    seed, heldout_seed
        Random states for the initial 60/40 split and the held-out 20/20 split.

    Returns
    -------
    SplitResult
        Disjoint and exhaustive splits with ordered identifiers and label counts.
    """

    normalized = _normalize_multilabels(labels_by_id)
    fit, held_out = _multilabel_shuffle_split(normalized, test_size=0.4, seed=seed)
    held_out_labels = {document_id: normalized[document_id] for document_id in held_out}
    calibration, validation = _multilabel_shuffle_split(
        held_out_labels, test_size=0.5, seed=heldout_seed
    )
    assignments = {
        "fit": fit,
        "calibration": calibration,
        "validation": validation,
    }
    return _build_result(assignments, normalized)


def stratified_single_label_split(
    labels_by_id: Mapping[str, str],
    *,
    seed: int = DEFAULT_SEED,
    heldout_seed: int = DEFAULT_HELDOUT_SEED,
) -> SplitResult:
    """Split single-label documents 60/20/20 by sklearn stratification."""

    normalized = _normalize_single_labels(labels_by_id)
    fit, held_out = _single_label_shuffle_split(
        normalized, test_size=0.4, seed=seed
    )
    held_out_labels = {document_id: normalized[document_id] for document_id in held_out}
    calibration, validation = _single_label_shuffle_split(
        held_out_labels, test_size=0.5, seed=heldout_seed
    )
    assignments = {
        "fit": fit,
        "calibration": calibration,
        "validation": validation,
    }
    return _build_result(assignments, normalized)


def split_wikigood_by_language(
    labels_by_language: Mapping[str, Mapping[str, Collection[str]]],
    *,
    seed: int = DEFAULT_SEED,
    heldout_seed: int = DEFAULT_HELDOUT_SEED,
) -> Mapping[str, SplitResult]:
    """Split each WikiGood language independently with multilabel balancing."""

    return {
        language: iterative_multilabel_split(
            labels_by_language[language], seed=seed, heldout_seed=heldout_seed
        )
        for language in sorted(labels_by_language)
    }


def split_20ng_official(
    train_labels_by_id: Mapping[str, str],
    test_labels_by_id: Mapping[str, str],
    *,
    seed: int = DEFAULT_HELDOUT_SEED,
) -> SplitResult:
    """Use official 20NG train as fit and split official test 50/50.

    Parameters
    ----------
    train_labels_by_id
        Cleaned documents from the official training boundary.
    test_labels_by_id
        Cleaned documents from the official test boundary.
    seed
        Random state for deterministic stratification within official test.
    """

    train = _normalize_single_labels(train_labels_by_id)
    test = _normalize_single_labels(test_labels_by_id)
    overlap = set(train).intersection(test)
    if overlap:
        raise ValueError(f"official train and test IDs overlap: {min(overlap)!r}")

    calibration, validation = _single_label_shuffle_split(
        test, test_size=0.5, seed=seed
    )
    combined = {
        "fit": list(train),
        "calibration": calibration,
        "validation": validation,
    }
    return _build_result(combined, train | test)


def build_vocabulary(
    lemmas_by_id: Mapping[str, Sequence[str]],
    fit_ids: Sequence[str],
    *,
    min_df: int = DEFAULT_MIN_DF,
    max_df: float | int = DEFAULT_MAX_DF,
) -> Vocabulary:
    """Build a document-frequency vocabulary using fit documents only.

    ``WIKIREF_MIN_DF`` and ``WIKIREF_MAX_DF`` expose the frozen WikiRef
    overrides. Tokens in each input sequence must already be canonical lemmas.

    Parameters
    ----------
    lemmas_by_id
        Document identifiers mapped to canonical ordered lemma sequences.
    fit_ids
        Ordered identifiers in the fit split. Other documents are never read.
    min_df, max_df
        Inclusive minimum and maximum document-frequency thresholds. A float
        ``max_df`` is a fraction in ``(0, 1]``; an integer is an absolute count.
    """

    if isinstance(min_df, bool) or not isinstance(min_df, int) or min_df < 1:
        raise ValueError("min_df must be a positive integer")
    if isinstance(max_df, bool) or not isinstance(max_df, (int, float)):
        raise ValueError("max_df must be a positive count or a fraction in (0, 1]")
    if isinstance(max_df, int):
        if max_df < 1:
            raise ValueError("integer max_df must be positive")
    elif not math.isfinite(max_df) or not 0.0 < max_df <= 1.0:
        raise ValueError("float max_df must be a finite fraction in (0, 1]")
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("fit_ids must not contain duplicates")

    frequencies: Counter[str] = Counter()
    for document_id in fit_ids:
        try:
            lemmas = lemmas_by_id[document_id]
        except KeyError as error:
            raise ValueError(f"missing fit document {document_id!r}") from error
        frequencies.update(set(lemmas))

    maximum = max_df if isinstance(max_df, int) else max_df * len(fit_ids)
    tokens = tuple(
        sorted(
            token
            for token, frequency in frequencies.items()
            if min_df <= frequency <= maximum
        )
    )
    retained_frequencies = {token: frequencies[token] for token in tokens}
    checksum = sha256(canonical_json_bytes(tokens)).hexdigest()
    return Vocabulary(tokens, retained_frequencies, min_df, max_df, checksum)


def build_manifest(
    *,
    sources: Mapping[str, Mapping[str, object]],
    preprocessing_versions: Mapping[str, str],
    preprocessing_checksums: Mapping[str, str],
    taxonomy_qids: Sequence[str],
    category_paths: Mapping[str, Sequence[str]],
    exclusions: Mapping[str, Sequence[str]],
    sampling_ids: Sequence[str],
    splits: SplitResult | Mapping[str, Sequence[str]],
    label_mapping: Mapping[str, str],
    label_semantics: str,
    ordered_rows_checksum: str,
    vocabulary_checksum: str,
) -> Manifest:
    """Build the required Intracoh 2.0 dataset manifest.

    The returned payload is canonical UTF-8 JSON with sorted keys and compact
    separators. Non-finite floats and non-JSON values are rejected.
    """

    from datetime import datetime
    from urllib.parse import urlsplit

    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("sources must not be empty")
    required_source_keys = {
        "acquisition_utc",
        "byte_size",
        "sha256",
        "encoding",
        "row_count",
        "ordered_columns",
        "document_id_rule",
        "revision",
        "license",
        "redistribution_restriction",
    }
    validated_sources: dict[str, dict[str, object]] = {}
    for source_name in sorted(sources, key=repr):
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("source names must be non-empty strings")
        identity = sources[source_name]
        if not isinstance(identity, Mapping):
            raise ValueError(f"source {source_name!r} identity must be a mapping")
        location_keys = {"uri", "local_path"}.intersection(identity)
        expected_keys = required_source_keys | location_keys
        actual_keys = set(identity)
        if len(location_keys) != 1 or actual_keys != expected_keys:
            missing = sorted(required_source_keys - actual_keys, key=repr)
            if not location_keys:
                missing.append("uri or local_path")
            unexpected = sorted(
                actual_keys - required_source_keys - {"uri", "local_path"}, key=repr
            )
            if len(location_keys) > 1:
                unexpected.append("uri and local_path are mutually exclusive")
            raise ValueError(
                f"source {source_name!r} identity mismatch: "
                f"missing={missing}, unexpected={unexpected}"
            )

        location_key = next(iter(location_keys))
        string_keys = {
            location_key,
            "acquisition_utc",
            "encoding",
            "document_id_rule",
            "revision",
            "license",
            "redistribution_restriction",
        }
        if any(
            not isinstance(identity[key], str) or not identity[key].strip()
            for key in string_keys
        ):
            raise ValueError(f"source {source_name!r} string fields must be non-empty")
        if location_key == "uri":
            parsed_uri = urlsplit(identity[location_key])
            if not parsed_uri.scheme or not (parsed_uri.netloc or parsed_uri.path):
                raise ValueError(f"source {source_name!r} uri must be absolute")
        acquisition_utc = str(identity["acquisition_utc"])
        try:
            acquired = datetime.fromisoformat(acquisition_utc.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(
                f"source {source_name!r} acquisition_utc must be ISO 8601"
            ) from error
        if acquired.utcoffset() is None or acquired.utcoffset().total_seconds() != 0:
            raise ValueError(f"source {source_name!r} acquisition_utc must be UTC")
        for key in ("byte_size", "row_count"):
            value = identity[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"source {source_name!r} {key} must be a non-negative integer"
                )
        checksum = identity["sha256"]
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(character not in "0123456789abcdef" for character in checksum)
        ):
            raise ValueError(
                f"source {source_name!r} sha256 must be lowercase hexadecimal"
            )
        columns = identity["ordered_columns"]
        if (
            isinstance(columns, (str, bytes))
            or not isinstance(columns, Sequence)
            or not columns
            or any(
                not isinstance(column, str) or not column.strip() for column in columns
            )
            or len(set(columns)) != len(columns)
        ):
            raise ValueError(
                f"source {source_name!r} ordered_columns must be unique non-empty strings"
            )
        try:
            "".encode(identity["encoding"])
        except LookupError as error:
            raise ValueError(f"source {source_name!r} encoding is unknown") from error
        validated_sources[source_name] = {
            key: list(value) if key == "ordered_columns" else value
            for key, value in identity.items()
        }

    if not isinstance(label_semantics, str) or label_semantics not in {
        "single_label",
        "multilabel",
    }:
        raise ValueError("label_semantics must be 'single_label' or 'multilabel'")
    if not isinstance(label_mapping, Mapping) or not label_mapping or any(
        not isinstance(label, str)
        or not label.strip()
        or not isinstance(canonical_label, str)
        or not canonical_label.strip()
        for label, canonical_label in label_mapping.items()
    ):
        raise ValueError("label_mapping must map non-empty strings to non-empty strings")
    if (
        not isinstance(ordered_rows_checksum, str)
        or len(ordered_rows_checksum) != 64
        or any(
            character not in "0123456789abcdef"
            for character in ordered_rows_checksum
        )
    ):
        raise ValueError("ordered_rows_checksum must be lowercase SHA-256 hexadecimal")

    ids_by_split = splits.ids_by_split if isinstance(splits, SplitResult) else splits
    actual_splits = set(ids_by_split)
    required_splits = set(SPLIT_NAMES)
    if actual_splits != required_splits:
        missing = sorted(required_splits - actual_splits)
        unexpected = sorted(actual_splits - required_splits)
        raise ValueError(f"split mismatch: missing={missing}, unexpected={unexpected}")
    ordered_splits = {
        split: {
            "ids": list(ids_by_split[split]),
            "checksum": sha256(canonical_json_bytes(ids_by_split[split])).hexdigest(),
        }
        for split in SPLIT_NAMES
    }
    _validate_split_ids({name: entry["ids"] for name, entry in ordered_splits.items()})
    if len(set(sampling_ids)) != len(sampling_ids):
        raise ValueError("sampling_ids must not contain duplicates")
    split_ids = {
        document_id
        for entry in ordered_splits.values()
        for document_id in entry["ids"]
    }
    if set(sampling_ids) != split_ids:
        raise ValueError("sampling_ids must equal the union of split IDs")

    content: dict[str, object] = {
        "schema_version": "intracoh-data-manifest-2.0",
        "sources": validated_sources,
        "preprocessing": {
            "versions": dict(preprocessing_versions),
            "checksums": dict(preprocessing_checksums),
        },
        "taxonomy": {
            "qids": sorted(set(taxonomy_qids)),
            "category_paths": {
                qid: list(category_paths[qid]) for qid in sorted(category_paths)
            },
        },
        "exclusions": {
            reason: list(exclusions[reason]) for reason in sorted(exclusions)
        },
        "sampling_ids": list(sampling_ids),
        "splits": ordered_splits,
        "label_mapping": dict(label_mapping),
        "label_semantics": label_semantics,
        "ordered_rows_checksum": ordered_rows_checksum,
        "vocabulary_checksum": vocabulary_checksum,
        "modeling_offsets": {
            "occurrence_index_base": 0,
            "raw_character_offsets_nullable": True,
        },
    }
    payload = canonical_json_bytes(content)
    return Manifest(content, payload, sha256(payload).hexdigest())


def canonical_json_bytes(value: object) -> bytes:
    """Serialize a value as canonical compact UTF-8 JSON, rejecting NaN/Inf."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _normalize_multilabels(
    labels_by_id: Mapping[str, Collection[str]],
) -> dict[str, frozenset[str]]:
    normalized: dict[str, frozenset[str]] = {}
    for document_id in sorted(labels_by_id):
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document IDs must be non-empty strings")
        labels = frozenset(labels_by_id[document_id])
        if any(not isinstance(label, str) or not label for label in labels):
            raise ValueError("labels must be non-empty strings")
        normalized[document_id] = labels
    return normalized


def _normalize_single_labels(labels_by_id: Mapping[str, str]) -> dict[str, frozenset[str]]:
    return _normalize_multilabels(
        {document_id: (label,) for document_id, label in labels_by_id.items()}
    )


def _multilabel_shuffle_split(
    labels_by_id: Mapping[str, frozenset[str]],
    *,
    test_size: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    document_ids = tuple(sorted(labels_by_id))
    labels = tuple(
        sorted({label for values in labels_by_id.values() for label in values})
    )
    indicator_matrix = [
        [label in labels_by_id[document_id] for label in labels]
        for document_id in document_ids
    ]
    if len(labels) < 2:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed,
        )
        strata = [row[0] if row else False for row in indicator_matrix]
        train_indices, test_indices = next(
            splitter.split([[0]] * len(document_ids), strata)
        )
    else:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed,
        )
        train_indices, test_indices = next(
            splitter.split([[0]] * len(document_ids), indicator_matrix)
        )
    return (
        [document_ids[index] for index in train_indices],
        [document_ids[index] for index in test_indices],
    )


def _single_label_shuffle_split(
    labels_by_id: Mapping[str, frozenset[str]],
    *,
    test_size: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    document_ids = tuple(sorted(labels_by_id))
    strata = [next(iter(labels_by_id[document_id])) for document_id in document_ids]
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )
    train_indices, test_indices = next(
        splitter.split([[0]] * len(document_ids), strata)
    )
    return (
        [document_ids[index] for index in train_indices],
        [document_ids[index] for index in test_indices],
    )


def _build_result(
    assignments: Mapping[str, Sequence[str]],
    labels_by_id: Mapping[str, Collection[str]],
) -> SplitResult:
    ordered = {name: tuple(sorted(assignments[name])) for name in SPLIT_NAMES}
    _validate_split_ids(ordered, expected_ids=set(labels_by_id))
    labels = sorted({label for values in labels_by_id.values() for label in values})
    counts = {
        split: {
            label: sum(label in labels_by_id[document_id] for document_id in ordered[split])
            for label in labels
        }
        for split in SPLIT_NAMES
    }
    return SplitResult(
        ordered["fit"],
        ordered["calibration"],
        ordered["validation"],
        counts,
    )


def _validate_split_ids(
    ids_by_split: Mapping[str, Sequence[str]],
    *,
    expected_ids: set[str] | None = None,
) -> None:
    seen: set[str] = set()
    for split in SPLIT_NAMES:
        identifiers = ids_by_split[split]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f"duplicate document ID within {split}")
        overlap = seen.intersection(identifiers)
        if overlap:
            raise ValueError(f"document ID occurs in multiple splits: {min(overlap)!r}")
        seen.update(identifiers)
    if expected_ids is not None and seen != expected_ids:
        raise RuntimeError("split assignment is not exhaustive")
