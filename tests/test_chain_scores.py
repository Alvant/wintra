"""Behavioral acceptance oracles for D-146 chain consistency."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from wintra.lib.chain_scores import (
    METHOD_UNAVAILABLE,
    STRUCTURAL_MISSING,
    VALID,
    score_annotated_chains,
    score_chain_consistency,
    validate_annotated_chain_score_payload,
    validate_chain_score_payload,
)
from wintra.lib.data_protocol import canonical_json_bytes
from wintra.lib.reference_chains import (
    OCCURRENCE_REASONS,
    ChainExtraction,
)


SPECIFIC_TOPICS = tuple(f"specific-{index:02d}" for index in range(20))


def _extraction(
    documents: tuple[tuple[str, tuple[str, ...]], ...],
    chain_indices: tuple[tuple[str, str, tuple[int, ...]], ...],
    *,
    dataset: str = "fixture",
    extractor: str = "tfidf",
) -> ChainExtraction:
    assignments = {
        (document_id, occurrence_index): chain_id
        for document_id, chain_id, indices in chain_indices
        for occurrence_index in indices
    }
    occurrences = []
    chains = []
    token_lookup = dict(documents)
    for document_id, tokens in documents:
        for occurrence_index, token in enumerate(tokens):
            chain_id = assignments[document_id, occurrence_index]
            occurrences.append(
                {
                    "chain_id": chain_id,
                    "document_id": document_id,
                    "document_labels": [],
                    "label_match": False,
                    "mapped_label": chain_id,
                    "margin": 1.0,
                    "occurrence_index": occurrence_index,
                    "posterior": 1.0,
                    "reason": "ACCEPTED",
                    "token": token,
                }
            )
    for document_id, chain_id, indices in chain_indices:
        chains.append(
            {
                "chain_id": chain_id,
                "document_id": document_id,
                "document_labels": [],
                "first_occurrence_index": indices[0],
                "label_match": False,
                "length": len(indices),
                "mapped_label": chain_id,
                "occurrence_indices": list(indices),
                "tokens": [token_lookup[document_id][index] for index in indices],
            }
        )
    reason_counts = Counter(row["reason"] for row in occurrences)
    return ChainExtraction(
        dataset,
        extractor,
        tuple(document_id for document_id, _ in documents),
        tuple(occurrences),
        tuple(chains),
        tuple((reason, reason_counts[reason]) for reason in OCCURRENCE_REASONS),
    )


def _score_inputs(
    documents: tuple[tuple[str, tuple[str, ...]], ...],
    extraction: ChainExtraction,
    phi: np.ndarray,
    vocabulary: tuple[str, ...],
    topics: tuple[str, ...],
) -> dict[str, object]:
    return {
        "validation_documents": documents,
        "phi": phi,
        "phi_dictionary_identity": tuple(("@word", token) for token in vocabulary),
        "phi_topic_ids": topics,
        "theta_validation": np.full(
            (len(topics), len(documents)), 1.0 / len(topics), dtype=np.float64
        ),
        "theta_topic_ids": topics,
        "theta_document_ids": tuple(document_id for document_id, _ in documents),
        "specific_topic_ids": SPECIFIC_TOPICS,
        "extraction": extraction,
    }


def test_chain_consistency_numeric_oracle_and_canonical_round_trip() -> None:
    """Full-topic posterior, many-to-one margins, and all means are exact."""

    vocabulary = ("a", "b", "c", "d", "filler")
    topics = SPECIFIC_TOPICS + ("background",)
    phi = np.empty((5, 21), dtype=np.float64)
    phi[:, 0] = (0.65, 0.25, 0.05, 0.05, 0.0)
    phi[:, 1] = (0.05, 0.10, 0.70, 0.10, 0.05)
    phi[:, 2:20] = np.asarray((0.01, 0.01, 0.01, 0.01, 0.96))[:, None]
    phi[:, 20] = (0.40, 0.30, 0.20, 0.08, 0.02)
    documents = (
        ("document-1", ("a", "a", "c", "c", "b", "b")),
        ("document-2", ("a", "a", "d", "d")),
    )
    extraction = _extraction(
        documents,
        (
            ("document-1", "chain-x", (0, 1)),
            ("document-1", "chain-y", (2, 3)),
            ("document-1", "chain-z", (4, 5)),
            ("document-2", "chain-v", (0, 1)),
            ("document-2", "chain-w", (2, 3)),
        ),
    )
    result = score_chain_consistency(
        **_score_inputs(documents, extraction, phi, vocabulary, topics)
    )

    a0, b0, c0, d0 = 0.65 / 1.28, 0.25 / 0.83, 0.05 / 1.13, 0.05 / 0.41
    a1, b1, c1, d1 = 0.05 / 1.28, 0.10 / 0.83, 0.70 / 1.13, 0.10 / 0.41
    expected_deltas = (
        a0 - max(c0, b0),
        c1 - max(a1, b1),
        b0 - max(a0, c0),
        a0 - d0,
        d1 - a1,
    )
    assert (result.status, result.reason) == (VALID, None)
    assert result.document_ids == ("document-1", "document-2")
    assert tuple(row.status for row in result.contributions) == (VALID,) * 5
    assert tuple(row.assigned_topic_id for row in result.contributions) == (
        SPECIFIC_TOPICS[0], SPECIFIC_TOPICS[1], SPECIFIC_TOPICS[0],
        SPECIFIC_TOPICS[0], SPECIFIC_TOPICS[1],
    )
    assert result.contributions[0].affinity == pytest.approx(a0)
    assert result.contributions[0].affinity != pytest.approx(0.65 / 0.88)
    assert tuple(row.delta for row in result.contributions) == pytest.approx(
        expected_deltas
    )
    assert result.contributions[2].delta < 0.0
    assert (result.total_chain_count, result.valid_chain_count) == (5, 5)
    assert (
        result.assignment_attempt_count, result.tie_count, result.tie_rate
    ) == (5, 0, 0.0)
    chain_micro = sum(expected_deltas) / 5
    document_macro = (
        sum(expected_deltas[:3]) / 3 + sum(expected_deltas[3:]) / 2
    ) / 2
    topic_zero = sum(expected_deltas[index] for index in (0, 2, 3)) / 3
    topic_one = sum(expected_deltas[index] for index in (1, 4)) / 2
    assert result.chain_micro_mean == pytest.approx(chain_micro)
    assert result.document_macro_mean == pytest.approx(document_macro)
    assert result.topic_macro_mean == pytest.approx((topic_zero + topic_one) / 2)
    assert result.topics[0].value == pytest.approx(topic_zero)
    assert result.topics[0].support_count == 3
    assert result.topics[1].value == pytest.approx(topic_one)
    assert result.topics[1].support_count == 2
    assert all(
        (row.status, row.reason, row.value, row.support_count)
        == (STRUCTURAL_MISSING, "NO_ASSIGNED_CHAINS", None, 0)
        for row in result.topics[2:]
    )

    validated = validate_chain_score_payload(
        result.to_dict(),
        expected_extraction=extraction,
        validation_documents=documents,
        phi_dictionary_identity=tuple(("@word", token) for token in vocabulary),
        expected_specific_topic_ids=SPECIFIC_TOPICS,
    )
    assert validated == result
    assert validated.canonical_bytes == result.canonical_bytes
    assert (
        validated.contributions[0].canonical_bytes
        == result.contributions[0].canonical_bytes
    )


def test_chain_consistency_missingness_and_fail_closed_payload_oracle() -> None:
    """All structural reasons remain local; identity and resealed drift fail closed."""

    vocabulary = ("tie", "winner", "low", "zero", "filler")
    phi = np.empty((5, 20), dtype=np.float64)
    phi[:, 0] = (0.20, 0.60, 0.10, 0.0, 0.10)
    phi[:, 1] = (0.20, 0.10, 0.10, 0.0, 0.60)
    phi[:, 2:] = np.asarray((0.01, 0.01, 0.01, 0.0, 0.97))[:, None]
    documents = (
        ("document-1", ("tie", "tie", "winner", "winner")),
        (
            "document-2",
            ("unknown", "unknown", "low", "low", "low", "unknown", "zero", "zero"),
        ),
    )
    extraction = _extraction(
        documents,
        (
            ("document-1", "tie-chain", (0, 1)),
            ("document-1", "single-chain", (2, 3)),
            ("document-2", "oov-chain", (0, 1)),
            ("document-2", "low-chain", (2, 3, 4, 5)),
            ("document-2", "zero-chain", (6, 7)),
        ),
    )
    inputs = _score_inputs(documents, extraction, phi, vocabulary, SPECIFIC_TOPICS)
    result = score_chain_consistency(**inputs)

    tie_affinity = 0.20 / 0.58
    winner_affinity = 0.60 / 0.88
    expected_delta = winner_affinity - tie_affinity
    assert (result.status, result.reason) == (VALID, None)
    assert tuple(row.reason for row in result.contributions) == (
        "ARGMAX_TIE", None, "ALL_OOV", "LOW_COVERAGE",
        "ZERO_DENOMINATOR",
    )
    assert result.contributions[1].delta == pytest.approx(expected_delta)
    assert tuple(
        (row.iv_occurrence_count, row.coverage) for row in result.contributions
    ) == (
        (2, 1.0), (2, 1.0), (0, 0.0), (3, 0.75), (2, 1.0),
    )
    assert (result.total_chain_count, result.valid_chain_count) == (5, 1)
    assert (
        result.assignment_attempt_count, result.tie_count, result.tie_rate
    ) == (2, 1, 0.5)
    assert result.chain_micro_mean == pytest.approx(expected_delta)
    assert result.document_macro_mean == pytest.approx(expected_delta)
    assert result.topic_macro_mean == pytest.approx(expected_delta)

    expected = {
        "expected_extraction": extraction,
        "validation_documents": documents,
        "phi_dictionary_identity": inputs["phi_dictionary_identity"],
        "expected_specific_topic_ids": SPECIFIC_TOPICS,
    }
    assert validate_chain_score_payload(result.to_dict(), **expected) == result

    unavailable = replace(
        extraction,
        extractor="global",
        occurrences=(),
        chains=(),
        reason_counts=tuple((reason, 0) for reason in OCCURRENCE_REASONS),
        method_status=METHOD_UNAVAILABLE,
        method_reason="no feasible blinded calibration point",
    )
    unavailable_result = score_chain_consistency(
        **_score_inputs(documents, unavailable, phi, vocabulary, SPECIFIC_TOPICS)
    )
    assert (
        unavailable_result.status,
        unavailable_result.reason,
        unavailable_result.total_chain_count,
        unavailable_result.chain_micro_mean,
    ) == (METHOD_UNAVAILABLE, "no feasible blinded calibration point", 0, None)
    assert all(row.reason == METHOD_UNAVAILABLE for row in unavailable_result.topics)
    assert validate_chain_score_payload(
        unavailable_result.to_dict(),
        expected_extraction=unavailable,
        validation_documents=documents,
        phi_dictionary_identity=inputs["phi_dictionary_identity"],
        expected_specific_topic_ids=SPECIFIC_TOPICS,
    ) == unavailable_result
    impossible_tfidf = replace(unavailable, extractor="tfidf")
    impossible_payload = unavailable_result.to_dict()
    impossible_payload["extractor"] = "tfidf"
    with pytest.raises(ValueError):
        validate_chain_score_payload(
            impossible_payload,
            expected_extraction=impossible_tfidf,
            validation_documents=documents,
            phi_dictionary_identity=inputs["phi_dictionary_identity"],
            expected_specific_topic_ids=SPECIFIC_TOPICS,
        )

    bad_inputs = []
    bad_inputs.append({**inputs, "theta_document_ids": ("document-2", "document-1")})
    bad_inputs.append(
        {**inputs, "validation_documents": documents + (documents[0],)}
    )
    bad_inputs.append(
        {
            **inputs,
            "phi_dictionary_identity": inputs["phi_dictionary_identity"]
            + (inputs["phi_dictionary_identity"][0],),
        }
    )
    bad_inputs.append(
        {
            **inputs,
            "extraction": replace(
                extraction, chains=tuple(reversed(extraction.chains))
            ),
        }
    )
    bad_inputs.append(
        {
            **inputs,
            "specific_topic_ids": SPECIFIC_TOPICS[:-1] + (SPECIFIC_TOPICS[0],),
        }
    )
    for bad in bad_inputs:
        with pytest.raises((TypeError, ValueError)):
            score_chain_consistency(**bad)

    payloads = []
    payload = result.to_dict()
    drift = deepcopy(payload)
    drift["document_ids"].reverse()
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["contributions"][1]["chain_id"] = drift["contributions"][0]["chain_id"]
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["contributions"][:2] = reversed(drift["contributions"][:2])
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["total_chain_count"] += 1
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["contributions"][3]["coverage"] = 1.0
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["contributions"][1]["iv_occurrence_count"] = 1
    drift["contributions"][1]["coverage"] = 0.5
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["contributions"][1]["chain_id"] = "fabricated-chain"
    payloads.append(drift)
    drift = deepcopy(payload)
    del drift["contributions"][0]["reason"]
    payloads.append(drift)
    drift = deepcopy(payload)
    drift["topics"][:2] = reversed(drift["topics"][:2])
    payloads.append(drift)
    for drift in payloads:
        resealed = json.loads(canonical_json_bytes(drift))
        with pytest.raises(ValueError):
            validate_chain_score_payload(resealed, **expected)


def test_streaming_score_preserves_canonical_result_and_rejects_bad_streams(tmp_path) -> None:
    """Per-document replay retains exact scores and all reference-stream checks."""

    from wintra.lib.chain_scores import score_chain_consistency_streaming

    documents = (
        ("empty-first", ()),
        ("document-1", ("a", "a", "b", "b", "z")),
        ("without-chains", ("z",)),
        ("document-2", ("b", "b", "a", "a")),
        ("structural-missing", ("z", "z", "a", "z")),
        ("empty-last", ()),
    )
    extraction = _extraction(
        documents,
        (
            ("document-1", "first", (0, 1)),
            ("document-1", "second", (2, 3)),
            ("document-1", "singleton", (4,)),
            ("without-chains", "singleton", (0,)),
            ("document-2", "first", (0, 1)),
            ("document-2", "second", (2, 3)),
            ("structural-missing", "all-oov", (0, 1)),
            ("structural-missing", "low-coverage", (2, 3)),
        ),
    )
    extraction = replace(extraction, chains=tuple(row for row in extraction.chains if row["length"] >= 2))
    phi = np.full((2, 20), 0.5)
    phi[:, 0] = (0.9, 0.1)
    phi[:, 1] = (0.1, 0.9)
    inputs = _score_inputs(documents, extraction, phi, ("a", "b"), SPECIFIC_TOPICS)
    expected = score_chain_consistency(**inputs)
    del inputs["extraction"]
    occurrence_path = tmp_path / "occurrences.jsonl"
    chain_path = tmp_path / "chains.jsonl"

    def write(rows, path):
        path.write_bytes(b"".join(canonical_json_bytes(row) + b"\n" for row in rows))

    def score(summary=None):
        return score_chain_consistency_streaming(
            **inputs, dataset=extraction.dataset, extractor=extraction.extractor,
            occurrences_path=occurrence_path, chains_path=chain_path,
            summary=extraction.to_summary() if summary is None else summary,
        )

    write(extraction.occurrences, occurrence_path)
    write(extraction.chains, chain_path)
    assert score().canonical_bytes == expected.canonical_bytes
    # Corruptions cover identity/order/EOF, assignment fields, chain metadata,
    # inventory (including singleton exclusion), and summary arithmetic.
    bad_occurrences = []
    for name, value in (
        ("occurrence_index", 1), ("token", "changed"),
        ("label_match", None), ("posterior", None),
        ("reason", "OOV"), ("document_labels", ["duplicate", "duplicate"]),
    ):
        rows = deepcopy(extraction.occurrences)
        rows[0][name] = value
        bad_occurrences.append(rows)
    bad_occurrences += [extraction.occurrences[:-1], extraction.occurrences + extraction.occurrences[-1:]]
    bad_occurrences.append(tuple(reversed(extraction.occurrences)))
    for rows in bad_occurrences:
        write(rows, occurrence_path)
        with pytest.raises(ValueError):
            score()
    write(extraction.occurrences, occurrence_path)
    bad_chains = [extraction.chains[:-1], tuple(reversed(extraction.chains))]
    for name, value in (("mapped_label", "changed"), ("length", 3), ("tokens", ["b", "b"])):
        rows = deepcopy(extraction.chains)
        rows[0][name] = value
        bad_chains.append(rows)
    for rows in bad_chains:
        write(rows, chain_path)
        with pytest.raises(ValueError):
            score()
    write(extraction.chains, chain_path)
    occurrence_path.write_bytes(occurrence_path.read_bytes().rstrip(b"\n"))
    with pytest.raises(ValueError):
        score()
    write(extraction.occurrences, occurrence_path)
    for name in extraction.to_summary():
        summary = deepcopy(extraction.to_summary())
        if name == "reason_counts":
            summary[name]["ACCEPTED"] += 1
        elif isinstance(summary[name], int):
            summary[name] += 1
        else:
            summary[name] = "changed"
        with pytest.raises(ValueError, match="summary"):
            score(summary)


def _annotated_inputs(documents, chains, phi, vocabulary, topics=SPECIFIC_TOPICS):
    return {
        "validation_documents": documents,
        "phi": phi,
        "phi_dictionary_identity": tuple(("@word", token) for token in vocabulary),
        "phi_topic_ids": topics,
        "theta_validation": np.full((len(topics), len(documents)), 1.0 / len(topics)),
        "theta_topic_ids": topics,
        "theta_document_ids": tuple(document_id for document_id, _ in documents),
        "specific_topic_ids": SPECIFIC_TOPICS,
        "dataset": "fixture",
        "chains": chains,
        "minimum_length": 2,
    }


def test_annotated_full_length_filter_removes_comparison_chains() -> None:
    """Thresholds use occurrences, including repetitions, before comparisons."""

    documents = (("doc", ("a",) * 5 + ("b",) * 2),)
    chains = [
        dict(chain_id="long", document_id="doc", label_id="x", occurrence_indices=list(range(5))),
        dict(chain_id="short", document_id="doc", label_id="y", occurrence_indices=[5, 6]),
    ]
    phi = np.full((2, 20), 0.5)
    phi[:, 0] = (0.9, 0.1)
    inputs = _annotated_inputs(documents, chains, phi, ("a", "b"))
    base = score_annotated_chains(**inputs)
    assert base.valid_chain_count == 1
    assert base.contributions[1].reason == "ARGMAX_TIE"
    assert base.contributions[0].affinity == pytest.approx(0.9 / 10.4)
    assert base.contributions[0].delta == pytest.approx(0.9 / 10.4 - 0.1 / 9.6)
    inputs["minimum_length"] = 5
    filtered = score_annotated_chains(**inputs)
    assert filtered.extractor == "llm"
    assert [(row.chain_id, row.occurrence_count, row.reason) for row in filtered.contributions] == [
        ("long", 5, "NO_COMPARISON_CHAIN"),
    ]
    assert validate_annotated_chain_score_payload(filtered.to_dict(), **inputs) == filtered
    inputs["minimum_length"] = 10
    assert score_annotated_chains(**inputs).total_chain_count == 0


def test_annotated_whole_document_and_zero_iv_theta() -> None:
    """Whole-document groups remain local; zero-IV documents need no Theta vector."""

    documents = (("iv", ("a",) * 10), ("oov", ("unknown",) * 10))
    chains = [
        dict(chain_id="all-iv", document_id="iv", label_id="x", occurrence_indices=list(range(10))),
        dict(chain_id="all-oov", document_id="oov", label_id="x", occurrence_indices=list(range(10))),
    ]
    phi = np.full((2, 20), 0.5)
    phi[:, 0] = (0.9, 0.1)
    inputs = _annotated_inputs(documents, chains, phi, ("a", "b"))
    inputs["theta_validation"][:, 1] = 0.0
    result = score_annotated_chains(**inputs)
    assert tuple(row.reason for row in result.contributions) == ("NO_COMPARISON_CHAIN", "ALL_OOV")
    assert result.document_ids == ("iv", "oov")
    assert result.assignment_attempt_count == 1
    assert validate_annotated_chain_score_payload(result.to_dict(), **inputs) == result
    inputs["theta_validation"][:, 0] = 0.0
    with pytest.raises(ValueError, match="probability distributions"):
        score_annotated_chains(**inputs)


def test_annotated_identity_validation_and_payload_reductions_fail_closed() -> None:
    """Canonical identities, disjoint ordered positions and saved reductions are bound."""

    documents = (("doc", ("a", "a", "b", "b")),)
    chains = [
        dict(chain_id="a", document_id="doc", label_id="x", occurrence_indices=[0, 1]),
        dict(chain_id="b", document_id="doc", label_id="y", occurrence_indices=[2, 3]),
    ]
    phi = np.full((2, 20), 0.5)
    phi[:, 0] = (0.9, 0.1)
    inputs = _annotated_inputs(documents, chains, phi, ("a", "b"))
    for field, replacement in (
        ("document_id", "other"), ("chain_id", ""), ("label_id", 7),
        ("label_id", "NONE"), ("label_id", "OTHER"), ("label_id", "AMBIGUOUS"),
        ("occurrence_indices", [0, True]), ("occurrence_indices", [1, 0]),
        ("occurrence_indices", [0, 0]), ("occurrence_indices", [0, 4]),
        ("occurrence_indices", [0]), ("occurrence_indices", "01"),
    ):
        broken = deepcopy(inputs)
        broken["chains"][0][field] = replacement
        with pytest.raises((TypeError, ValueError)):
            score_annotated_chains(**broken)
    for mutation in ("overlap", "order", "duplicate", "threshold", "topics", "documents"):
        broken = deepcopy(inputs)
        if mutation == "overlap":
            broken["chains"][1]["occurrence_indices"] = [1, 2]
        elif mutation == "order":
            broken["chains"].reverse()
        elif mutation == "duplicate":
            broken["chains"][1]["chain_id"] = "a"
        elif mutation == "threshold":
            broken["minimum_length"] = True
        elif mutation == "topics":
            broken["theta_topic_ids"] = tuple(reversed(SPECIFIC_TOPICS))
        else:
            broken["theta_document_ids"] = ("other",)
        with pytest.raises((TypeError, ValueError)):
            score_annotated_chains(**broken)
    result = score_annotated_chains(**inputs)
    for field, replacement in (
        ("total_chain_count", 3), ("chain_micro_mean", 0.8), ("extractor", "tfidf"),
        ("document_ids", ["other"]),
    ):
        payload = result.to_dict()
        payload[field] = replacement
        with pytest.raises(ValueError):
            validate_annotated_chain_score_payload(payload, **inputs)
    payload = result.to_dict()
    payload["contributions"][0]["chain_id"] = "other"
    with pytest.raises(ValueError):
        validate_annotated_chain_score_payload(payload, **inputs)


def test_annotated_posteriors_missingness_and_historical_round_trip() -> None:
    """Annotation scoring preserves all-topic background mass, ties and missingness."""

    topics = SPECIFIC_TOPICS + ("background",)
    vocabulary = ("tie", "winner", "zero", "filler")
    phi = np.zeros((4, 21))
    phi[:, 0] = (0.2, 0.6, 0.0, 0.2)
    phi[:, 1] = (0.2, 0.1, 0.0, 0.7)
    phi[:, 2:20] = np.array((0.01, 0.01, 0.0, 0.98))[:, None]
    phi[:, 20] = (0.4, 0.3, 0.0, 0.3)
    documents = (("doc", ("tie",) * 2 + ("winner",) * 2 + ("zero",) * 2 + ("unknown",) * 2
                  + ("winner", "winner", "winner", "unknown")),)
    indices = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9, 10, 11))
    chain_rows = tuple(("doc", f"chain-{i}", group) for i, group in enumerate(indices))
    extraction = _extraction(documents, chain_rows)
    historical_inputs = _score_inputs(documents, extraction, phi, vocabulary, topics)
    historical = score_chain_consistency(**historical_inputs)
    chains = [dict(chain_id=chain_id, document_id=doc, label_id=str(i), occurrence_indices=list(group))
              for i, (doc, chain_id, group) in enumerate(chain_rows)]
    inputs = _annotated_inputs(documents, chains, phi, vocabulary, topics)
    annotated = score_annotated_chains(**inputs)
    assert annotated.contributions == historical.contributions
    assert tuple(row.reason for row in annotated.contributions) == (
        "ARGMAX_TIE", None, "ZERO_DENOMINATOR", "ALL_OOV", "LOW_COVERAGE",
    )
    assert annotated.contributions[1].affinity == pytest.approx(0.6 / 1.18)
    assert validate_annotated_chain_score_payload(annotated.to_dict(), **inputs) == annotated
    assert validate_chain_score_payload(
        historical.to_dict(), expected_extraction=extraction,
        validation_documents=documents,
        phi_dictionary_identity=historical_inputs["phi_dictionary_identity"],
        expected_specific_topic_ids=SPECIFIC_TOPICS,
    ) == historical


def test_annotated_singletons_require_explicit_opt_in_and_change_comparisons():
    documents = (("doc", ("a", "a", "b")),)
    chains = [dict(chain_id="long", document_id="doc", label_id="x", occurrence_indices=[0, 1]),
              dict(chain_id="singleton", document_id="doc", label_id="y", occurrence_indices=[2])]
    phi = np.full((2, 20), 0.5)
    phi[:, 0] = (0.9, 0.1)
    inputs = _annotated_inputs(documents, chains, phi, ("a", "b"))
    inputs['minimum_length'] = 1
    with pytest.raises(ValueError):
        score_annotated_chains(**inputs)
    result = score_annotated_chains(**inputs, allow_singletons=True)
    assert result.total_chain_count == 2
    assert result.contributions[0].delta == pytest.approx(0.9 / 10.4 - 0.1 / 9.6)
    assert result.contributions[1].occurrence_count == 1
    assert validate_annotated_chain_score_payload(result.to_dict(), **inputs, allow_singletons=True) == result
    with pytest.raises(ValueError):
        validate_annotated_chain_score_payload(result.to_dict(), **inputs)
    historical = dict(inputs, chains=chains[:1], minimum_length=2)
    assert score_annotated_chains(**historical).contributions[0].reason == 'NO_COMPARISON_CHAIN'


def test_annotated_length_three_boundary_recomputes_competitor_margin():
    documents = (("doc", ("a",) * 4 + ("b",) * 3 + ("c",) * 2),)
    chains = [dict(chain_id=label, document_id="doc", label_id=label, occurrence_indices=indices)
              for label, indices in (("a", list(range(4))), ("b", list(range(4, 7))), ("c", [7, 8]))]
    phi = np.full((3, 20), 1 / 3)
    phi[:, 0] = (0.7, 0.1, 0.2)
    phi[:, 1] = (0.1, 0.7, 0.2)
    inputs = _annotated_inputs(documents, chains, phi, ("a", "b", "c"))
    before = score_annotated_chains(**inputs)
    inputs["minimum_length"] = 3
    with pytest.raises(ValueError, match="allow_threshold_three"):
        score_annotated_chains(**inputs)
    after = score_annotated_chains(**inputs, allow_threshold_three=True)
    assert [row.occurrence_count for row in after.contributions] == [4, 3]
    assert after.contributions[0].delta > before.contributions[0].delta
    assert (after.contributions[0].affinity - after.contributions[0].delta) == pytest.approx(0.1 / 6.8)
    assert validate_annotated_chain_score_payload(after.to_dict(), **inputs, allow_threshold_three=True) == after
    inputs["chains"] = [chains[0], dict(chains[1], occurrence_indices=[4, 5]), chains[2]]
    alone = score_annotated_chains(**inputs, allow_threshold_three=True)
    assert alone.total_chain_count == 1
    assert alone.contributions[0].reason == "NO_COMPARISON_CHAIN"


def test_annotated_length_three_preserves_missingness_and_ties():
    vocabulary = ("tie", "winner", "zero", "filler")
    phi = np.zeros((4, 20))
    phi[:, 0] = (0.2, 0.6, 0, 0.2)
    phi[:, 1] = (0.2, 0.1, 0, 0.7)
    phi[:, 2:] = np.array((0.01, 0.01, 0, 0.98))[:, None]
    tokens = ("tie",) * 3 + ("winner",) * 3 + ("zero",) * 3 + ("unknown",) * 3 + ("winner", "winner", "unknown")
    documents = (("doc", tokens),)
    chains = [dict(chain_id=str(i), document_id="doc", label_id=str(i), occurrence_indices=list(range(i * 3, i * 3 + 3))) for i in range(5)]
    inputs = _annotated_inputs(documents, chains, phi, vocabulary)
    inputs["minimum_length"] = 3
    result = score_annotated_chains(**inputs, allow_threshold_three=True)
    assert tuple(row.reason for row in result.contributions) == ("ARGMAX_TIE", None, "ZERO_DENOMINATOR", "ALL_OOV", "LOW_COVERAGE")
    assert validate_annotated_chain_score_payload(result.to_dict(), **inputs, allow_threshold_three=True) == result


def test_permuted_chain_scores_match_scalar_contributions_on_shared_labels():
    from wintra.lib.chain_permutation import _document_scores
    from wintra.lib.chain_scores import _chain_contributions, _prepare_chain

    # Include a 4/5-covered chain, a low-coverage chain, tied winners, zero
    # posterior denominator, common winning topics, and a chain consisting of OOVs.
    labels = np.repeat(np.arange(8), [5, 5, 4, 2, 2, 2, 2, 2])
    iv = np.ones(len(labels), dtype=bool)
    iv[[1, 12, 13, 22, 23]] = False
    tokens = tuple(str(i) if known else "oov" for i, known in enumerate(iv))
    token_rows = {tokens[i]: i for i in np.flatnonzero(iv)}
    weights = np.tile([.7, .2, .1], (len(labels), 1))
    weights[5:10] = [.8, .1, .1]
    weights[14:16] = [.45, .45, .1]
    weights[16:18] = 0
    weights[18:22] = [0, 0, 1]
    posterior = weights[iv].copy()
    posterior[posterior.sum(axis=1) == 0] = np.nan
    # The second model has exactly the reverse topic order of the first.
    models = np.stack((posterior, posterior[:, ::-1]), axis=1)
    sums, counts = _document_scores(labels, iv, models, np.random.default_rng(18), 9)

    rng = np.random.default_rng(18)
    assignments = np.tile(labels, (9, 1))
    for stratum in (iv, ~iv):
        assignments[1:, stratum] = rng.permuted(assignments[1:, stratum], axis=1)
    for draw, assignment in enumerate(assignments):
        chains = []
        for label in np.unique(labels):
            indices = np.flatnonzero(assignment == label).tolist()
            chain = dict(document_id="doc", chain_id=str(label), occurrence_indices=indices,
                         first_occurrence_index=indices[0])
            chains.append(_prepare_chain(chain, tokens, 0, weights, np.ones((3, 1)), token_rows, (0, 1, 2)))
        contributions = _chain_contributions(chains, ("a", "b", "c"))
        for t, topic in enumerate(("a", "b", "c")):
            deltas = [c.delta for c in contributions if c.assigned_topic_id == topic and c.delta is not None]
            np.testing.assert_equal(counts[draw, (0, 1), (t, 2 - t)], len(deltas))
            np.testing.assert_allclose(sums[draw, (0, 1), (t, 2 - t)], sum(deltas), atol=1e-14)
