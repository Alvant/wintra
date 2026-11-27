"""Pure canonical reference-chain extraction and blinded support summaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, log
from typing import Iterable, Mapping, Sequence

import numpy as np

from .tfidf_redesign import (
    TfidfV2Bank,
    assign_tfidf_v2_token,
    build_final_tfidf_v2_bank,
)


TIE_TOLERANCE = 1e-12
TFIDF_MAX_TERMS = 50
OCCURRENCE_REASONS = (
    "OOV",
    "NONFINITE_DENOMINATOR",
    "ZERO_DENOMINATOR",
    "ARGMAX_TIE",
    "NON_GOOD_WINNER",
    "BELOW_POSTERIOR",
    "BELOW_MARGIN",
    "ACCEPTED",
)
EXTRACTORS = ("global", "per-label", "tfidf")
DATASETS = ("20ng", "postnauka", "watan-2004", "wikigood-ru", "wikiref")
SUCCEEDED = "SUCCEEDED"
METHOD_UNAVAILABLE = "METHOD_UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class ChainExtraction:
    """Deterministic occurrence decisions and valid chain rows."""

    dataset: str
    extractor: str
    document_ids: tuple[str, ...]
    occurrences: tuple[dict[str, object], ...]
    chains: tuple[dict[str, object], ...]
    reason_counts: tuple[tuple[str, int], ...]
    tfidf_bank: tuple[dict[str, object], ...] = ()
    method_status: str = SUCCEEDED
    method_reason: str | None = None

    def to_summary(self) -> dict[str, object]:
        if self.method_status == METHOD_UNAVAILABLE:
            return {
                "dataset": self.dataset,
                "document_count": len(self.document_ids),
                "extractor": self.extractor,
                "method_reason": self.method_reason,
                "method_status": self.method_status,
            }
        accepted_groups = Counter(
            (str(row["document_id"]), str(row["chain_id"]))
            for row in self.occurrences
            if row["reason"] == "ACCEPTED"
        )
        documents_with_chains = {str(row["document_id"]) for row in self.chains}
        return {
            "chain_count": len(self.chains),
            "dataset": self.dataset,
            "document_count": len(self.document_ids),
            "empty_document_count": len(self.document_ids) - len(documents_with_chains),
            "extractor": self.extractor,
            "method_reason": self.method_reason,
            "method_status": self.method_status,
            "occurrence_count": len(self.occurrences),
            "reason_counts": dict(self.reason_counts),
            "short_chain_count": sum(length == 1 for length in accepted_groups.values()),
            "short_chain_occurrences": sum(length for length in accepted_groups.values() if length < 2),
            "valid_chain_occurrences": sum(
                int(row["length"]) for row in self.chains
            ),
        }


def parse_vw_documents(lines: Sequence[str], main_modality: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Parse canonical one-modality VW lines without changing token order."""

    documents: list[tuple[str, tuple[str, ...]]] = []
    for raw in lines:
        line = raw[:-1] if raw.endswith("\n") else raw
        fields = line.split(" ")
        if (
            len(fields) < 2
            or any(not field for field in fields)
            or fields[1] != f"|{main_modality}"
            or any("|" in field for field in fields[2:])
        ):
            raise ValueError("VW line differs from the canonical main-modality schema")
        documents.append((fields[0], tuple(fields[2:])))
    identifiers = tuple(identifier for identifier, _ in documents)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("VW document identifiers must be unique")
    return tuple(documents)


def extract_label_itar_chains(
    *,
    dataset: str,
    branch: str,
    phi: object,
    theta: object,
    dictionary_identity: Sequence[tuple[str, str]],
    topic_ids: Sequence[str],
    good_topic_labels: Mapping[str, str],
    documents: Sequence[tuple[str, Sequence[str]]],
    document_labels: Mapping[str, Sequence[str]],
    posterior_threshold: float,
    margin_threshold: float,
) -> ChainExtraction:
    """Extract one Label-ITAR branch from final reference Phi/validation Theta."""

    if branch not in ("global", "per-label"):
        raise ValueError("Label-ITAR branch must be global or per-label")
    ids, token_rows = _dictionary(dictionary_identity)
    topics = _identifiers(topic_ids, "topic_ids")
    docs = _documents(documents, document_labels)
    phi_values = _matrix(phi, (len(ids), len(topics)), "phi")
    theta_values = _matrix(theta, (len(topics), len(docs)), "theta")
    if np.any(phi_values < 0.0) or np.any(theta_values < 0.0):
        raise ValueError("Phi and Theta must be non-negative")
    mapping = dict(good_topic_labels)
    if not mapping or any(topic not in topics or not label for topic, label in mapping.items()):
        raise ValueError("good-topic mapping differs from the final reference topics")
    _threshold(posterior_threshold, "posterior_threshold")
    _threshold(margin_threshold, "margin_threshold")

    rows: list[dict[str, object]] = []
    for document_index, (document_id, tokens) in enumerate(docs):
        labels = list(document_labels[document_id])
        for occurrence_index, token in enumerate(tokens):
            row: dict[str, object] = {
                "chain_id": None,
                "document_id": document_id,
                "document_labels": labels,
                "label_match": None,
                "mapped_label": None,
                "margin": None,
                "occurrence_index": occurrence_index,
                "posterior": None,
                "reason": None,
                "token": token,
            }
            token_index = token_rows.get(token)
            if token_index is None:
                row["reason"] = "OOV"
                rows.append(row)
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                weights = phi_values[token_index] * theta_values[:, document_index]
                denominator = float(weights.sum(dtype=np.float64))
            if not isfinite(denominator):
                row["reason"] = "NONFINITE_DENOMINATOR"
            elif denominator <= 0.0:
                row["reason"] = "ZERO_DENOMINATOR"
            else:
                posterior = weights / denominator
                order = np.argsort(-posterior, kind="stable")
                winner_index, runner_up_index = int(order[0]), int(order[1])
                top = float(posterior[winner_index])
                margin = top - float(posterior[runner_up_index])
                row["posterior"], row["margin"] = top, margin
                winner = topics[winner_index]
                mapped_label = mapping.get(winner)
                if margin <= TIE_TOLERANCE:
                    row["reason"] = "ARGMAX_TIE"
                elif mapped_label is None:
                    row["reason"] = "NON_GOOD_WINNER"
                elif top < posterior_threshold:
                    row["reason"] = "BELOW_POSTERIOR"
                elif margin < margin_threshold:
                    row["reason"] = "BELOW_MARGIN"
                else:
                    row.update(
                        chain_id=winner,
                        mapped_label=mapped_label,
                        label_match=mapped_label in labels,
                        reason="ACCEPTED",
                    )
            rows.append(row)
    return _finalize(dataset, branch, docs, rows)


def extract_per_topic_label_itar_chains(
    *,
    dataset: str,
    branch: str,
    phi: object,
    theta: object,
    dictionary_identity: Sequence[tuple[str, str]],
    topic_ids: Sequence[str],
    retained_topic_labels: Mapping[str, str],
    topic_thresholds: Mapping[str, tuple[float, float]],
    documents: Sequence[tuple[str, Sequence[str]]],
    document_labels: Mapping[str, Sequence[str]],
) -> ChainExtraction:
    """Extract Label-ITAR chains with retained-topic-specific thresholds."""

    if branch not in ("global", "per-label"):
        raise ValueError("Label-ITAR branch must be global or per-label")
    ids, token_rows = _dictionary(dictionary_identity)
    topics = _identifiers(topic_ids, "topic_ids")
    if len(topics) < 2:
        raise ValueError("topic_ids must contain at least two topics for a margin")
    docs = _documents(documents, document_labels)
    phi_values = _matrix(phi, (len(ids), len(topics)), "phi")
    theta_values = _matrix(theta, (len(topics), len(docs)), "theta")
    if np.any(phi_values < 0.0) or np.any(theta_values < 0.0):
        raise ValueError("Phi and Theta must be non-negative")
    mapping = dict(retained_topic_labels)
    if not mapping or any(
        topic not in topics or not isinstance(label, str) or not label
        for topic, label in mapping.items()
    ):
        raise ValueError("retained-topic mapping differs from the final reference topics")
    if not isinstance(topic_thresholds, Mapping) or set(topic_thresholds) != set(mapping):
        raise ValueError("topic thresholds must exactly match retained topics")
    thresholds: dict[str, tuple[float, float]] = {}
    for topic in mapping:
        values = topic_thresholds[topic]
        if (
            isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or len(values) != 2
        ):
            raise ValueError("topic thresholds must be posterior/margin pairs")
        posterior_threshold, margin_threshold = values
        _threshold(posterior_threshold, "posterior_threshold")
        _threshold(margin_threshold, "margin_threshold")
        thresholds[topic] = (posterior_threshold, margin_threshold)

    rows: list[dict[str, object]] = []
    for document_index, (document_id, tokens) in enumerate(docs):
        labels = list(document_labels[document_id])
        for occurrence_index, token in enumerate(tokens):
            row: dict[str, object] = {
                "chain_id": None,
                "document_id": document_id,
                "document_labels": labels,
                "label_match": None,
                "mapped_label": None,
                "margin": None,
                "occurrence_index": occurrence_index,
                "posterior": None,
                "reason": None,
                "token": token,
            }
            token_index = token_rows.get(token)
            if token_index is None:
                row["reason"] = "OOV"
                rows.append(row)
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                weights = phi_values[token_index] * theta_values[:, document_index]
                denominator = float(weights.sum(dtype=np.float64))
            if not isfinite(denominator):
                row["reason"] = "NONFINITE_DENOMINATOR"
            elif denominator <= 0.0:
                row["reason"] = "ZERO_DENOMINATOR"
            else:
                posterior = weights / denominator
                order = np.argsort(-posterior, kind="stable")
                winner_index, runner_up_index = int(order[0]), int(order[1])
                top = float(posterior[winner_index])
                margin = top - float(posterior[runner_up_index])
                row["posterior"], row["margin"] = top, margin
                winner = topics[winner_index]
                mapped_label = mapping.get(winner)
                if margin <= TIE_TOLERANCE:
                    row["reason"] = "ARGMAX_TIE"
                elif mapped_label is None:
                    row["reason"] = "NON_GOOD_WINNER"
                else:
                    posterior_threshold, margin_threshold = thresholds[winner]
                    if top < posterior_threshold:
                        row["reason"] = "BELOW_POSTERIOR"
                    elif margin < margin_threshold:
                        row["reason"] = "BELOW_MARGIN"
                    else:
                        row.update(
                            chain_id=winner,
                            mapped_label=mapped_label,
                            label_match=mapped_label in labels,
                            reason="ACCEPTED",
                        )
            rows.append(row)
    return _finalize(dataset, branch, docs, rows)


def extract_tfidf_chains(
    *,
    dataset: str,
    fit_documents: Sequence[tuple[str, Sequence[str]]],
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    document_labels: Mapping[str, Sequence[str]],
    eligible_labels: Sequence[str],
    vocabulary: Sequence[str],
) -> ChainExtraction:
    """Build the fit-only class TF-IDF bank and extract validation chains."""

    labels = _identifiers(eligible_labels, "eligible_labels")
    vocab = frozenset(_identifiers(vocabulary, "vocabulary"))
    fit = _documents(fit_documents, document_labels)
    validation = _documents(validation_documents, document_labels)
    label_set = set(labels)
    term_counts = {label: Counter() for label in labels}
    totals = Counter()
    for document_id, tokens in fit:
        for label in document_labels[document_id]:
            if label not in label_set:
                continue
            eligible_tokens = tuple(token for token in tokens if token in vocab)
            term_counts[label].update(eligible_tokens)
            totals[label] += len(eligible_tokens)
    label_frequency = Counter(
        token
        for label in labels
        for token in term_counts[label]
        if term_counts[label][token] > 0
    )
    scores: dict[str, dict[str, float]] = {label: {} for label in labels}
    bank: list[dict[str, object]] = []
    for label in labels:
        if totals[label] == 0:
            continue
        candidates = [
            (
                token,
                term_counts[label][token]
                / totals[label]
                * (log((1 + len(labels)) / (1 + label_frequency[token])) + 1.0),
            )
            for token in term_counts[label]
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        cutoff = candidates[min(TFIDF_MAX_TERMS, len(candidates)) - 1][1]
        retained = [item for item in candidates if item[1] >= cutoff]
        for rank, (token, score) in enumerate(retained, 1):
            scores[label][token] = score
            bank.append({"label": label, "rank": rank, "score": score, "token": token})

    rows: list[dict[str, object]] = []
    for document_id, tokens in validation:
        document_label_values = list(document_labels[document_id])
        for occurrence_index, token in enumerate(tokens):
            row: dict[str, object] = {
                "chain_id": None,
                "document_id": document_id,
                "document_labels": document_label_values,
                "label_match": None,
                "mapped_label": None,
                "margin": None,
                "occurrence_index": occurrence_index,
                "posterior": None,
                "reason": None,
                "token": token,
            }
            if token not in vocab:
                row["reason"] = "OOV"
            else:
                ranked = sorted(
                    ((scores[label].get(token, 0.0), label) for label in labels),
                    key=lambda item: (-item[0], item[1]),
                )
                top, winner = ranked[0]
                second = ranked[1][0] if len(ranked) > 1 else 0.0
                row["posterior"], row["margin"] = top, top - second
                if top <= 0.0:
                    row["reason"] = "NON_GOOD_WINNER"
                elif top - second <= TIE_TOLERANCE:
                    row["reason"] = "ARGMAX_TIE"
                else:
                    row.update(
                        chain_id=winner,
                        mapped_label=winner,
                        label_match=winner in document_label_values,
                        reason="ACCEPTED",
                    )
            rows.append(row)
    result = _finalize(dataset, "tfidf", validation, rows)
    return ChainExtraction(
        result.dataset,
        result.extractor,
        result.document_ids,
        result.occurrences,
        result.chains,
        result.reason_counts,
        tuple(bank),
    )


def extract_final_tfidf_v2_chains(
    *,
    dataset: str,
    fit_documents: Sequence[tuple[str, Sequence[str]]],
    validation_documents: Sequence[tuple[str, Sequence[str]]],
    document_labels: Mapping[str, Sequence[str]],
    eligible_labels: Sequence[str],
    vocabulary: Sequence[str],
    stopwords: Sequence[str],
    prebuilt_bank: TfidfV2Bank | None = None,
) -> ChainExtraction:
    """Extract final shared chains with the accepted c-TF-IDF v2 science."""

    validation = _documents(validation_documents, document_labels)
    if prebuilt_bank is not None and (
        prebuilt_bank.dataset != dataset
        or prebuilt_bank.labels != tuple(eligible_labels)
        or prebuilt_bank.vocabulary != frozenset(vocabulary)
        or fit_documents
    ):
        raise ValueError("prebuilt final TF-IDF bank identity differs")
    bank = prebuilt_bank or build_final_tfidf_v2_bank(
        dataset=dataset,
        fit_documents=_documents(fit_documents, document_labels),
        document_labels=document_labels,
        eligible_labels=eligible_labels,
        vocabulary=vocabulary,
        stopwords=stopwords,
    )
    rows: list[dict[str, object]] = []
    for document_id, tokens in validation:
        document_label_values = list(document_labels[document_id])
        for occurrence_index, token in enumerate(tokens):
            reason, winner, score, margin = assign_tfidf_v2_token(bank, token)
            row: dict[str, object] = {
                "chain_id": None,
                "document_id": document_id,
                "document_labels": document_label_values,
                "label_match": None,
                "mapped_label": None,
                "margin": margin,
                "occurrence_index": occurrence_index,
                "posterior": score,
                "reason": {
                    "EXCLUDED": "NON_GOOD_WINNER",
                    "NOT_RETAINED": "NON_GOOD_WINNER",
                }.get(reason, reason),
                "token": token,
            }
            if winner is not None:
                row.update(
                    chain_id=winner,
                    mapped_label=winner,
                    label_match=winner in document_label_values,
                )
            rows.append(row)
    result = _finalize(dataset, "tfidf", validation, rows)
    return ChainExtraction(
        result.dataset,
        result.extractor,
        result.document_ids,
        result.occurrences,
        result.chains,
        result.reason_counts,
        tuple(
            {
                "label": row["label"],
                "rank": row["rank"],
                "score": row["score"],
                "token": row["token"],
            }
            for row in bank.rows
        ),
    )


def build_blinded_support_report(extractions: Iterable[ChainExtraction], *, dataset_scope: Sequence[str] = DATASETS) -> dict[str, object]:
    """Aggregate the exact five-by-three reference-chain support population."""

    scope = _identifiers(dataset_scope, "dataset_scope")
    items, seen = [], set()
    iterator = iter(extractions)
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            break
        key = (item.dataset, item.extractor)
        if key in seen:
            raise ValueError("support report contains duplicate populations")
        seen.add(key)
        if item.method_status == METHOD_UNAVAILABLE:
            if (
                item.extractor == "tfidf"
                or not isinstance(item.method_reason, str)
                or not item.method_reason.strip()
                or item.occurrences
                or item.chains
                or item.tfidf_bank
                or dict(item.reason_counts)
                != {reason: 0 for reason in OCCURRENCE_REASONS}
            ):
                raise ValueError("METHOD_UNAVAILABLE support sentinel differs")
        elif item.method_status != SUCCEEDED or item.method_reason is not None:
            raise ValueError("support method status differs")
        items.append(_support_item(item))
        del item
    if seen != {(dataset, extractor) for dataset in scope for extractor in EXTRACTORS}:
        raise ValueError("support report requires five datasets by three extractors")
    items.sort(key=lambda row: (row["dataset"], row["extractor"]))
    return {
        "hard_support_thresholds": False,
        "items": items,
        "schema_version": "intracoh-blinded-reference-support-1",
        "status": "BLINDED_SUPPORT_ONLY / NO EXECUTION AUTHORITY",
    }


def _finalize(
    dataset: str,
    extractor: str,
    documents: tuple[tuple[str, tuple[str, ...]], ...],
    occurrence_rows: Sequence[dict[str, object]],
) -> ChainExtraction:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in occurrence_rows:
        if row["reason"] == "ACCEPTED":
            grouped[(str(row["document_id"]), str(row["chain_id"]))].append(row)
    chains = []
    doc_order = {identifier: index for index, (identifier, _) in enumerate(documents)}
    for (document_id, chain_id), rows in grouped.items():
        if len(rows) < 2:
            continue
        first = int(rows[0]["occurrence_index"])
        chains.append(
            {
                "chain_id": chain_id,
                "document_id": document_id,
                "document_labels": rows[0]["document_labels"],
                "first_occurrence_index": first,
                "label_match": rows[0]["label_match"],
                "length": len(rows),
                "mapped_label": rows[0]["mapped_label"],
                "occurrence_indices": [int(row["occurrence_index"]) for row in rows],
                "tokens": [str(row["token"]) for row in rows],
            }
        )
    chains.sort(key=lambda row: (doc_order[str(row["document_id"])], row["first_occurrence_index"], row["chain_id"]))
    reasons = Counter(str(row["reason"]) for row in occurrence_rows)
    if set(reasons) - set(OCCURRENCE_REASONS):
        raise AssertionError("non-canonical occurrence reason")
    return ChainExtraction(
        dataset=dataset,
        extractor=extractor,
        document_ids=tuple(identifier for identifier, _ in documents),
        occurrences=tuple(dict(row) for row in occurrence_rows),
        chains=tuple(chains),
        reason_counts=tuple((reason, reasons[reason]) for reason in OCCURRENCE_REASONS),
    )


def _support_item(extraction: ChainExtraction) -> dict[str, object]:
    if extraction.method_status == METHOD_UNAVAILABLE:
        return {
            "dataset": extraction.dataset,
            "document_count": len(extraction.document_ids),
            "extractor": extraction.extractor,
            "method_reason": extraction.method_reason,
            "method_status": extraction.method_status,
        }
    reason_counts = dict(extraction.reason_counts)
    total = len(extraction.occurrences)
    iv = total - reason_counts["OOV"]
    valid_by_document = Counter(str(row["document_id"]) for row in extraction.chains)
    chains_by_id = Counter(str(row["chain_id"]) for row in extraction.chains)
    occurrences_by_id = Counter()
    documents_by_id: dict[str, set[str]] = defaultdict(set)
    lengths_by_id: dict[str, list[int]] = defaultdict(list)
    transfer_by_id = Counter()
    mapped_labels: dict[str, str] = {}
    for row in extraction.chains:
        chain_id = str(row["chain_id"])
        occurrences_by_id[chain_id] += int(row["length"])
        documents_by_id[chain_id].add(str(row["document_id"]))
        lengths_by_id[chain_id].append(int(row["length"]))
        transfer_by_id[chain_id] += bool(row["label_match"])
        mapped_label = str(row["mapped_label"])
        if chain_id in mapped_labels and mapped_labels[chain_id] != mapped_label:
            raise ValueError("one chain identity maps to multiple labels")
        mapped_labels[chain_id] = mapped_label
    valid_occurrences = sum(occurrences_by_id.values())
    accepted_groups = Counter(
        (str(row["document_id"]), str(row["chain_id"]))
        for row in extraction.occurrences
        if row["reason"] == "ACCEPTED"
    )
    per_chain = [
        {
            "chain_count": chains_by_id[chain_id],
            "chain_id": chain_id,
            "concentration": chains_by_id[chain_id] / len(extraction.chains) if extraction.chains else 0.0,
            "distinct_documents": len(documents_by_id[chain_id]),
            "label_match_count": transfer_by_id[chain_id],
            "label_match_rate": transfer_by_id[chain_id] / chains_by_id[chain_id],
            "lengths": sorted(lengths_by_id[chain_id]),
            "mapped_label": mapped_labels[chain_id],
            "occurrences": occurrences_by_id[chain_id],
        }
        for chain_id in sorted(chains_by_id)
    ]
    return {
        "chain_count": len(extraction.chains),
        "dataset": extraction.dataset,
        "document_count": len(extraction.document_ids),
        "document_coverage_count": sum(count >= 2 for count in valid_by_document.values()),
        "document_coverage_rate": sum(count >= 2 for count in valid_by_document.values()) / len(extraction.document_ids) if extraction.document_ids else 0.0,
        "empty_document_count": len(extraction.document_ids) - len(valid_by_document),
        "extractor": extraction.extractor,
        "full_token_coverage": valid_occurrences / total if total else 0.0,
        "iv_token_coverage": valid_occurrences / iv if iv else 0.0,
        "method_reason": extraction.method_reason,
        "method_status": extraction.method_status,
        "per_chain": per_chain,
        "reason_counts": reason_counts,
        "short_chain_count": sum(length == 1 for length in accepted_groups.values()),
        "short_chain_occurrences": sum(length for length in accepted_groups.values() if length < 2),
        "valid_chain_occurrences": valid_occurrences,
    }


def _dictionary(value: Sequence[tuple[str, str]]) -> tuple[tuple[tuple[str, str], ...], dict[str, int]]:
    rows = tuple(tuple(row) for row in value)
    if not rows or any(len(row) != 2 or not row[0] or not row[1] for row in rows):
        raise ValueError("dictionary_identity must contain non-empty class/token rows")
    if len(set(rows)) != len(rows) or len({row[0] for row in rows}) != 1:
        raise ValueError("dictionary_identity must be unique and single-modality")
    tokens = tuple(row[1] for row in rows)
    if len(set(tokens)) != len(tokens):
        raise ValueError("dictionary token identities must be unique")
    return rows, {token: index for index, token in enumerate(tokens)}


def _identifiers(value: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be an ordered identity sequence")
    result = tuple(value)
    if not result or any(not isinstance(item, str) or not item for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique non-empty strings")
    return result


def _documents(value: Sequence[tuple[str, Sequence[str]]], labels: Mapping[str, Sequence[str]]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    documents = tuple((identifier, tuple(tokens)) for identifier, tokens in value)
    identifiers = tuple(identifier for identifier, _ in documents)
    if not identifiers or len(set(identifiers)) != len(identifiers) or set(identifiers) - set(labels):
        raise ValueError("documents and label identities differ")
    if any(not identifier or any(not isinstance(token, str) or not token for token in tokens) for identifier, tokens in documents):
        raise ValueError("documents contain an invalid identity or token")
    if any(isinstance(labels[identifier], (str, bytes)) for identifier in identifiers):
        raise ValueError("document labels must be sequences")
    return documents


def _matrix(value: object, shape: tuple[int, int], name: str) -> np.ndarray:
    source = np.asarray(value)
    if source.ndim != 2 or source.dtype.kind not in "iuf" or source.shape != shape:
        raise ValueError(f"{name} matrix shape or type differs")
    return np.ascontiguousarray(source, dtype=np.float64)


def _threshold(value: float, name: str) -> None:
    if not isinstance(value, float) or not isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite float in [0, 1]")
