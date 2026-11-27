"""Pure streaming science for the blinded D-152 class-TF-IDF redesign pilot."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, log1p, sqrt
import re
from typing import Callable, Iterable, Mapping, Sequence
from unicodedata import category


METHOD_ID = "tfidf-v2-combined"
DATASETS = ("20ng", "postnauka", "watan-2004", "wikigood-ru", "wikiref")
MAX_TERMS = 50
TIE_TOLERANCE = 1e-12
PLACEHOLDER = re.compile(r"<[^<>]+>\Z")
REASONS = ("OOV", "EXCLUDED", "NOT_RETAINED", "ARGMAX_TIE", "ACCEPTED")
FINAL_EXCLUSION_REASONS = (
    "placeholder",
    "pure_number",
    "no_unicode_letter",
    "stopword",
    "universal",
)


@dataclass(frozen=True, slots=True)
class TfidfV2Bank:
    """Bounded fit aggregates and their deterministic retained bank."""

    dataset: str
    labels: tuple[str, ...]
    rows: tuple[dict[str, object], ...]
    scores: Mapping[str, Mapping[str, float]]
    vocabulary: frozenset[str]
    excluded: frozenset[str]
    fit_document_count: int
    unlabeled_document_count: int
    raw_occurrence_count: int
    retained_occurrence_count: int
    exclusion_counts: Mapping[str, int]


def build_tfidf_v2_bank(
    *,
    dataset: str,
    fit_lines: Iterable[str],
    expected_document_ids: Sequence[str],
    document_labels: Mapping[str, Sequence[str]],
    eligible_labels: Sequence[str],
    vocabulary: Sequence[str],
    main_modality: str,
    stopwords: Sequence[str],
) -> TfidfV2Bank:
    """Aggregate fit documents once and construct the exact D-152 bank."""

    if dataset not in DATASETS:
        raise ValueError("D-152 dataset differs")

    def documents() -> Iterable[tuple[str, tuple[str, ...]]]:
        for expected_id, raw in _paired_lines(expected_document_ids, fit_lines, "fit"):
            document_id, tokens = parse_vw_line(raw, main_modality)
            if document_id != expected_id:
                raise ValueError("fit VW document order differs from splits.json")
            yield document_id, tokens

    return _build_tfidf_v2_bank(
        dataset=dataset,
        fit_documents=documents(),
        document_labels=document_labels,
        eligible_labels=eligible_labels,
        vocabulary=vocabulary,
        stopwords=stopwords,
        unicode_letter_gate=False,
    )


def build_final_tfidf_v2_bank(
    *,
    dataset: str,
    fit_documents: Sequence[tuple[str, Sequence[str]]],
    document_labels: Mapping[str, Sequence[str]],
    eligible_labels: Sequence[str],
    vocabulary: Sequence[str],
    stopwords: Sequence[str],
) -> TfidfV2Bank:
    """Construct the final shared c-TF-IDF bank with the Unicode-letter gate."""

    return _build_tfidf_v2_bank(
        dataset=dataset,
        fit_documents=fit_documents,
        document_labels=document_labels,
        eligible_labels=eligible_labels,
        vocabulary=vocabulary,
        stopwords=stopwords,
        unicode_letter_gate=True,
    )


def _build_tfidf_v2_bank(
    *,
    dataset: str,
    fit_documents: Iterable[tuple[str, Sequence[str]]],
    document_labels: Mapping[str, Sequence[str]],
    eligible_labels: Sequence[str],
    vocabulary: Sequence[str],
    stopwords: Sequence[str],
    unicode_letter_gate: bool,
) -> TfidfV2Bank:
    labels = _identifiers(eligible_labels, "eligible labels")
    vocab = frozenset(_identifiers(vocabulary, "vocabulary"))
    stop = frozenset(stopwords)
    if tuple(stopwords) != tuple(sorted(stopwords)) or any(word != word.casefold() for word in stop):
        raise ValueError("D-152 stopwords must be a sorted casefolded array")
    label_set = set(labels)
    counts = {label: Counter() for label in labels}
    raw_occurrences = unlabeled = document_count = 0
    for document_id, source_tokens in fit_documents:
        tokens = tuple(source_tokens)
        if not isinstance(document_id, str) or not document_id or any(
            not isinstance(token, str) or not token for token in tokens
        ):
            raise ValueError("fit documents contain an invalid identity or token")
        values = document_labels.get(document_id)
        if values is None or isinstance(values, (str, bytes)):
            raise ValueError("fit document label identity differs")
        eligible = tuple(label for label in values if label in label_set)
        document_count += 1
        if not eligible:
            unlabeled += 1
            continue
        in_vocabulary = tuple(token for token in tokens if token in vocab)
        raw_occurrences += len(in_vocabulary) * len(eligible)
        for label in eligible:
            counts[label].update(in_vocabulary)

    label_frequency = Counter(
        token for label in labels for token, count in counts[label].items() if count > 0
    )
    universal = {token for token, frequency in label_frequency.items() if frequency == len(labels)}
    if unicode_letter_gate:
        exclusions = {
            token: reason
            for token in vocab
            if (reason := _final_exclusion_reason(token, stop, universal)) is not None
        }
        excluded = set(exclusions)
        exclusion_counts = {
            reason: sum(
                count
                for label in labels
                for token, count in counts[label].items()
                if exclusions.get(token) == reason
            )
            for reason in FINAL_EXCLUSION_REASONS
        }
    else:
        excluded = {
            token for token in vocab
            if PLACEHOLDER.fullmatch(token) is not None
            or token.isdigit()
            or token.casefold() in stop
            or token in universal
        }
        exclusion_counts = {
            "placeholder": sum(counts[label][token] for label in labels for token in counts[label] if PLACEHOLDER.fullmatch(token) is not None),
            "pure_number": sum(counts[label][token] for label in labels for token in counts[label] if token.isdigit()),
            "stopword": sum(counts[label][token] for label in labels for token in counts[label] if token.casefold() in stop),
            "universal": sum(counts[label][token] for label in labels for token in universal),
        }
    retained_counts = {
        label: Counter({token: count for token, count in counts[label].items() if token not in excluded})
        for label in labels
    }
    totals = {label: sum(retained_counts[label].values()) for label in labels}
    if any(total <= 0 for total in totals.values()):
        raise ValueError("every eligible label must retain positive fit mass")
    mean_total = sum(totals.values()) / len(labels)
    global_frequency = Counter(
        {token: sum(retained_counts[label][token] for label in labels) for token in vocab - excluded}
    )
    rows: list[dict[str, object]] = []
    scores: dict[str, dict[str, float]] = {label: {} for label in labels}
    for label in labels:
        candidates = []
        for token, count in retained_counts[label].items():
            frequency = global_frequency[token]
            score = sqrt(count / totals[label]) * log1p(mean_total / frequency)
            if not isfinite(score) or score <= 0.0:
                raise ValueError("D-152 score must be finite and positive")
            candidates.append((token, count, frequency, score))
        candidates.sort(key=lambda item: (-item[3], item[0]))
        cutoff = candidates[min(MAX_TERMS, len(candidates)) - 1][3]
        for rank, (token, count, frequency, score) in enumerate(
            (item for item in candidates if item[3] >= cutoff), 1
        ):
            scores[label][token] = score
            rows.append({
                "count": count,
                "global_frequency": frequency,
                "label": label,
                "label_total": totals[label],
                "mean_label_total": mean_total,
                "rank": rank,
                "score": score,
                "token": token,
            })
    return TfidfV2Bank(
        dataset=dataset,
        labels=labels,
        rows=tuple(rows),
        scores=scores,
        vocabulary=vocab,
        excluded=frozenset(excluded),
        fit_document_count=document_count,
        unlabeled_document_count=unlabeled,
        raw_occurrence_count=raw_occurrences,
        retained_occurrence_count=sum(totals.values()),
        exclusion_counts=exclusion_counts,
    )


def assign_tfidf_v2_token(
    bank: TfidfV2Bank, token: str,
) -> tuple[str, str | None, float | None, float | None]:
    """Return the canonical unique-maximum decision and its score evidence."""

    if token not in bank.vocabulary:
        return "OOV", None, None, None
    if token in bank.excluded:
        return "EXCLUDED", None, 0.0, 0.0
    ranked = sorted(
        ((bank.scores[label].get(token, 0.0), label) for label in bank.labels),
        key=lambda item: (-item[0], item[1]),
    )
    top, winner = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    margin = top - second
    if top <= 0.0:
        return "NOT_RETAINED", None, top, margin
    if margin <= TIE_TOLERANCE:
        return "ARGMAX_TIE", None, top, margin
    return "ACCEPTED", winner, top, margin


def stream_tfidf_v2_chains(
    *,
    bank: TfidfV2Bank,
    validation_lines: Iterable[str],
    expected_document_ids: Sequence[str],
    document_labels: Mapping[str, Sequence[str]],
    main_modality: str,
    emit: Callable[[dict[str, object]], None],
) -> tuple[dict[str, object], dict[str, object]]:
    """Assign validation occurrences and emit only canonical valid chain rows."""

    reasons = Counter()
    chain_counts = Counter()
    chain_occurrences = Counter()
    chain_documents: dict[str, set[str]] = defaultdict(set)
    chain_lengths: dict[str, Counter[int]] = defaultdict(Counter)
    label_matches = Counter()
    example_state: dict[str, dict[str, object]] = {
        label: {"first": {}, "length_counts": Counter(), "longest": None, "token_counts": Counter(), "token_best": {}}
        for label in bank.labels
    }
    documents_with_chains = document_coverage = chain_count = valid_occurrences = 0
    short_chain_count = short_chain_occurrences = 0
    for expected_id, raw in _paired_lines(expected_document_ids, validation_lines, "validation"):
        document_id, tokens = parse_vw_line(raw, main_modality)
        if document_id != expected_id:
            raise ValueError("validation VW document order differs from splits.json")
        labels = document_labels.get(document_id)
        if labels is None or isinstance(labels, (str, bytes)):
            raise ValueError("validation document label identity differs")
        groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for index, token in enumerate(tokens):
            reason, winner, _, _ = assign_tfidf_v2_token(bank, token)
            reasons[reason] += 1
            if winner is not None:
                groups[winner].append((index, token))
        valid_in_document = 0
        for chain_id, occurrences in sorted(groups.items(), key=lambda item: (item[1][0][0], item[0])):
            if len(occurrences) < 2:
                short_chain_count += 1
                short_chain_occurrences += 1
                continue
            row = {
                "chain_id": chain_id,
                "document_id": document_id,
                "document_labels": list(labels),
                "first_occurrence_index": occurrences[0][0],
                "label_match": chain_id in labels,
                "length": len(occurrences),
                "mapped_label": chain_id,
                "occurrence_indices": [index for index, _ in occurrences],
                "tokens": [token for _, token in occurrences],
            }
            emit(row)
            chain_count += 1
            valid_in_document += 1
            valid_occurrences += len(occurrences)
            chain_counts[chain_id] += 1
            chain_occurrences[chain_id] += len(occurrences)
            chain_documents[chain_id].add(document_id)
            chain_lengths[chain_id][len(occurrences)] += 1
            label_matches[chain_id] += chain_id in labels
            _observe_example(example_state[chain_id], row)
        documents_with_chains += valid_in_document > 0
        document_coverage += valid_in_document >= 2
    summary = {
        "chain_count": chain_count,
        "dataset": bank.dataset,
        "document_count": len(expected_document_ids),
        "document_coverage_count": document_coverage,
        "document_coverage_rate": document_coverage / len(expected_document_ids) if expected_document_ids else 0.0,
        "empty_document_count": len(expected_document_ids) - documents_with_chains,
        "extractor": METHOD_ID,
        "full_token_coverage": valid_occurrences / sum(reasons.values()) if reasons else 0.0,
        "iv_token_coverage": valid_occurrences / (sum(reasons.values()) - reasons["OOV"]) if sum(reasons.values()) > reasons["OOV"] else 0.0,
        "per_chain": [{
            "chain_count": chain_counts[label],
            "chain_id": label,
            "concentration": chain_counts[label] / chain_count if chain_count else 0.0,
            "distinct_documents": len(chain_documents[label]),
            "label_match_count": label_matches[label],
            "label_match_rate": label_matches[label] / chain_counts[label] if chain_counts[label] else 0.0,
            "length_counts": {
                str(length): count for length, count in sorted(chain_lengths[label].items())
            },
            "mapped_label": label,
            "occurrences": chain_occurrences[label],
        } for label in bank.labels if chain_counts[label]],
        "reason_counts": {reason: reasons[reason] for reason in REASONS},
        "short_chain_count": short_chain_count,
        "short_chain_occurrences": short_chain_occurrences,
        "valid_chain_occurrences": valid_occurrences,
    }
    examples = {
        "dataset": bank.dataset,
        "items": [_finish_examples(label, example_state[label]) for label in bank.labels],
    }
    return summary, examples


def parse_vw_line(raw: str, main_modality: str) -> tuple[str, tuple[str, ...]]:
    """Parse one canonical prepared main-modality VW line."""

    line = raw[:-1] if raw.endswith("\n") else raw
    fields = line.split(" ")
    if len(fields) < 2 or any(not field for field in fields) or fields[1] != f"|{main_modality}" or any("|" in token for token in fields[2:]):
        raise ValueError("VW line differs from the canonical main-modality schema")
    return fields[0], tuple(fields[2:])


def _final_exclusion_reason(
    token: str, stopwords: frozenset[str], universal: set[str],
) -> str | None:
    if PLACEHOLDER.fullmatch(token) is not None:
        return "placeholder"
    if token.isdigit():
        return "pure_number"
    if not any(category(character).startswith("L") for character in token):
        return "no_unicode_letter"
    if token.casefold() in stopwords:
        return "stopword"
    if token in universal:
        return "universal"
    return None


def _paired_lines(expected: Sequence[str], lines: Iterable[str], split: str):
    iterator = iter(lines)
    for identifier in expected:
        try:
            raw = next(iterator)
        except StopIteration:
            raise ValueError(f"{split} VW ended before splits.json") from None
        yield identifier, raw
    try:
        next(iterator)
    except StopIteration:
        return
    raise ValueError(f"{split} VW has rows beyond splits.json")


def _identifiers(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be an ordered array")
    result = tuple(values)
    if not result or any(not isinstance(value, str) or not value for value in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique non-empty strings")
    return result


def _observe_example(state: dict[str, object], row: dict[str, object]) -> None:
    length = int(row["length"])
    compact = _example(row)
    first = state["first"]
    first.setdefault(length, compact)
    state["length_counts"][length] += 1
    longest = state["longest"]
    if longest is None or length > int(longest["length"]):
        state["longest"] = compact
    counts = Counter(row["tokens"])
    state["token_counts"].update(counts)
    for token, count in counts.items():
        previous = state["token_best"].get(token)
        if previous is None or count > previous[0]:
            state["token_best"][token] = (count, compact)


def _example(row: Mapping[str, object] | None) -> dict[str, object] | None:
    if row is None:
        return None
    return {
        "document_id": row["document_id"],
        "first_occurrence_index": row["first_occurrence_index"],
        "length": row["length"],
        "tokens": list(row["tokens"][:5]),
    }


def _finish_examples(label: str, state: Mapping[str, object]) -> dict[str, object]:
    first = state["first"]
    if not first:
        return {"frequent": None, "label": label, "longest": None, "ordinary": None}
    histogram = state["length_counts"]
    modal_count = max(histogram.values())
    modal_length = min(length for length, count in histogram.items() if count == modal_count)
    totals = state["token_counts"]
    maximum = max(totals.values())
    token = min(token for token, count in totals.items() if count == maximum)
    frequent_row = state["token_best"][token][1]
    return {
        "frequent": {"chain": frequent_row, "count": maximum, "token": token},
        "label": label,
        "longest": state["longest"],
        "ordinary": first[modal_length],
    }
