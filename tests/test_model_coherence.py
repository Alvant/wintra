"""Behavioral oracle for the D-116 weighted-coherence foundation."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wintra.lib import model_coherence
from wintra.lib.model_coherence import (
    INVALID,
    STRUCTURAL_MISSING,
    VALID,
    build_weighted_pair_statistics,
    score_cv_coherence,
    score_legacy_coherence,
    score_standard_coherence,
    score_weighted_coherence,
)


SPECIFIC_TOPICS = tuple(f"specific-{index:02d}" for index in range(20))
BACKGROUND_TOPICS = ("background",)
TOPICS = SPECIFIC_TOPICS + BACKGROUND_TOPICS
DICTIONARY = (("@word", "a"), ("@word", "b"), ("@word", "c"))
DOCUMENT_IDS = ("d1", "d2", "d3", "d4")
VW_LINES = (
    "d1 |@word a a b",
    "d2 |@word a a b",
    "d3 |@word a b c",
    "d4 |@word b " + " ".join(("oov",) * 10) + " c",
)


def test_weighted_pair_statistics_large_path_preserves_sorted_identity(
    tmp_path: Path,
) -> None:
    tokens = tuple(f"t{index:03d}" for index in range(250))
    source = tmp_path / "fit.vw"
    source.write_text("d |@word " + " ".join(tokens) + "\n", encoding="utf-8")
    statistics = build_weighted_pair_statistics(
        source, tuple(("@word", token) for token in tokens), main_modality="@word"
    )
    counts = Counter(
        (left, right)
        for distance in range(1, 11)
        for left in range(len(tokens) - distance)
        for right in (left + distance,)
    )
    counts.update({(right, left): count for (left, right), count in counts.items()})
    expected = np.asarray(
        [(left, right, count) for (left, right), count in sorted(counts.items())],
        dtype="<u8",
    )
    actual = statistics.directed_pair_counts_array()
    assert isinstance(statistics.directed_pair_counts, np.memmap)
    assert not actual.flags.writeable
    assert np.array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()
    assert statistics.identity_sha256 == (
        "47da30bd745dfea852e6d6a443a3152dfc4dc57bd0f84c1f6737246414126d97"
    )


def test_weighted_pair_runs_merge_beyond_fan_in_and_clean_inputs(tmp_path: Path) -> None:
    runs = []
    expected = Counter()
    for index in range(40):
        pairs = ((2, 1), (11, 2), (2**32 + 1, 2))
        run = tmp_path / f"run-{index:06d}.u64le"
        np.asarray(pairs, dtype="<u8").tofile(run)
        runs.append(run)
        expected.update(dict(pairs))
    result, peak_bytes = model_coherence._merge_pair_runs(tmp_path, runs)
    rows = np.asarray(result, dtype="<u8").reshape((-1, 3))
    canonical = np.asarray(
        [(key >> 32, key & 0xFFFF_FFFF, count)
         for key, count in sorted(expected.items())],
        dtype="<u8",
    )
    assert rows.tobytes() == canonical.tobytes()
    assert peak_bytes == 40 * 3 * 16 + 3 * 16
    assert {path.name for path in tmp_path.iterdir()} == {"directed-pair-counts.u64le"}


def _fixture() -> tuple[object, np.ndarray, np.ndarray]:
    statistics = build_weighted_pair_statistics(
        VW_LINES, DICTIONARY, main_modality="@word"
    )
    phi = np.full((3, 21), 1.0 / 3.0)
    phi[:, 0] = (0.6, 0.3, 0.1)
    phi[:, 1] = (0.1, 0.3, 0.6)
    phi[:, -1] = (0.3, 0.4, 0.3)
    theta = np.zeros((21, 4))
    theta[[0, 1, 2, 20], 0] = (0.5, 0.2, 0.2, 0.1)
    theta[:, 1] = theta[:, 0]
    theta[[0, 1, 2, 20], 2] = (0.1, 0.2, 0.1, 0.6)
    theta[0, 3] = 1.0
    return statistics, phi, theta


def _score(statistics: object, phi: object, theta: object, **changes: object):
    arguments = {
        "fit_vw_lines": VW_LINES,
        "phi": phi,
        "phi_dictionary_identity": DICTIONARY,
        "phi_topic_ids": TOPICS,
        "theta_fit": theta,
        "theta_topic_ids": TOPICS,
        "theta_document_ids": DOCUMENT_IDS,
        "specific_topic_ids": SPECIFIC_TOPICS,
        "background_topic_ids": BACKGROUND_TOPICS,
        "theta_num_document_passes": 10,
        "theta_reuse_theta": False,
    }
    arguments.update(changes)
    return score_weighted_coherence(statistics, **arguments)


def _observation(result: object, topic: str, relevance: str, association: str):
    return next(
        row
        for row in result.observations
        if (row.topic_id, row.relevance, row.association)
        == (topic, relevance, association)
    )


def test_weighted_compact_statistics_matches_tuple_and_cleans_scratch(
    tmp_path: Path,
) -> None:
    statistics, phi, theta = _fixture()
    path = tmp_path / "pairs.u8"
    np.asarray(statistics.directed_pair_counts, dtype="<u8").tofile(path)
    compact = replace(
        statistics,
        directed_pair_counts=np.memmap(
            path, dtype="<u8", mode="r", shape=(len(statistics.directed_pair_counts), 3)
        ),
    )
    scratch = tmp_path / "scratch"
    class VisibleLines(tuple):
        def __iter__(self):
            masks = list(scratch.glob("weighted-topics-*/topic-masks.u4"))
            assert len(masks) == 1
            assert masks[0].stat().st_size == 4 * len(statistics.directed_pair_counts)
            return super().__iter__()

    expected = _score(
        statistics, phi, theta, scratch_dir=scratch, fit_vw_lines=VisibleLines(VW_LINES)
    )
    actual = _score(compact, phi, theta, scratch_dir=scratch)
    assert actual == expected
    assert list(scratch.iterdir()) == []
    with pytest.raises(ValueError, match="fit corpus identity differs"):
        _score(compact, phi, theta, scratch_dir=scratch,
               fit_vw_lines=("wrong |@word a a b", *VW_LINES[1:]))
    assert list(scratch.iterdir()) == []


def test_weighted_repeated_pair_unions_posterior_topic_masks(tmp_path: Path) -> None:
    lines = ("d1 |@word a b", "d2 |@word a b")
    statistics = build_weighted_pair_statistics(lines, DICTIONARY, main_modality="@word")
    phi = np.full((3, 21), 1.0 / 3.0)
    theta = np.zeros((21, 2))
    theta[0, 0] = 1.0
    theta[1, 1] = 1.0
    result = _score(
        statistics, phi, theta, fit_vw_lines=lines,
        theta_document_ids=("d1", "d2"), scratch_dir=tmp_path,
    )
    assert _observation(result, "specific-00", "posterior", "pmi").unordered_distinct_type_pair_count == 1
    assert _observation(result, "specific-01", "posterior", "pmi").unordered_distinct_type_pair_count == 1
    assert _observation(result, "specific-02", "posterior", "pmi").unordered_distinct_type_pair_count == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("change", ("identity", "order", "symmetry", "marginals"))
def test_weighted_compact_statistics_rejects_invalid_rows(
    tmp_path: Path, change: str,
) -> None:
    statistics, phi, theta = _fixture()
    rows = np.asarray(statistics.directed_pair_counts, dtype="<u8").copy()
    marginals = statistics.marginal_counts
    if change == "identity":
        identity_sha256 = "0" * 64
    else:
        if change == "order":
            rows[[0, 1]] = rows[[1, 0]]
        elif change == "symmetry":
            rows[1, 2] += 1
        else:
            marginals = (marginals[0] + 1, *marginals[1:])
        identity_sha256 = model_coherence._statistics_identity(
            statistics.main_modality, statistics.document_ids,
            statistics.corpus_sha256, statistics.dictionary_sha256,
            rows, marginals, statistics.total_directed_pairs,
        )
    rows.flags.writeable = False
    compact = replace(
        statistics, directed_pair_counts=rows, marginal_counts=marginals,
        identity_sha256=identity_sha256,
    )
    with pytest.raises(ValueError, match="pair-statistics"):
        _score(compact, phi, theta, scratch_dir=tmp_path)


@pytest.mark.parametrize("compact", (False, True))
def test_weighted_statistics_totals_use_exact_python_integers(compact: bool) -> None:
    statistics, _, _ = _fixture()
    rows = [list(row) for row in statistics.directed_pair_counts]
    delta = 2**64 - rows[1][2] - 1
    rows[1][2] += delta
    rows[3][2] += delta
    marginals = (
        statistics.marginal_counts[0] + delta,
        statistics.marginal_counts[1] + delta,
        statistics.marginal_counts[2],
    )
    counts = np.asarray(rows, dtype="<u8") if compact else tuple(map(tuple, rows))
    if compact:
        counts.flags.writeable = False
    total = statistics.total_directed_pairs + 2 * delta
    identity = model_coherence._statistics_identity(
        statistics.main_modality, statistics.document_ids,
        statistics.corpus_sha256, statistics.dictionary_sha256,
        counts, marginals, total,
    )
    changed = replace(
        statistics, directed_pair_counts=counts, marginal_counts=marginals,
        total_directed_pairs=total, identity_sha256=identity,
    )
    assert model_coherence._validated_statistics(changed) is counts


def test_weighted_coherence_matches_hand_calculated_micro_oracle() -> None:
    """Directed probabilities, weighted variants, support, and roles are exact."""

    statistics, phi, theta = _fixture()
    distance_ten = build_weighted_pair_statistics(
        ("distance-10 |@word a " + " ".join(("oov",) * 9) + " b",),
        DICTIONARY,
        main_modality="@word",
    )

    assert distance_ten.total_directed_pairs == 2
    assert distance_ten.directed_pair_counts == ((0, 1, 1), (1, 0, 1))
    assert statistics.total_directed_pairs == 18
    assert statistics.marginal_counts == (10, 6, 2)
    assert statistics.directed_pair_counts == (
        (0, 0, 4),
        (0, 1, 5),
        (0, 2, 1),
        (1, 0, 5),
        (1, 2, 1),
        (2, 0, 1),
        (2, 1, 1),
    )

    result = _score(statistics, phi, theta)

    assert result.status == VALID
    assert result.reason is None
    assert len(result.observations) == 126
    expected = {
        ("posterior", "pmi"): 0.5630182724436325,
        ("posterior", "ppmi"): 0.5675443868346602,
        ("posterior", "npmi"): 0.30269333755928146,
        ("phi", "pmi"): 0.5138773318888544,
        ("phi", "ppmi"): 0.5285390279654513,
        ("phi", "npmi"): 0.27046873828368256,
    }
    for key, value in expected.items():
        row = _observation(result, "specific-00", *key)
        assert row.status == VALID
        assert row.value == pytest.approx(value)
        assert row.positive_weight_occurrence_pair_count == 7
        assert row.unordered_distinct_type_pair_count == 3
        assert row.direction == "maximize"
    assert _observation(
        result, "specific-00", "posterior", "pmi"
    ).effective_sample_size == pytest.approx(4.835940431818235)
    assert _observation(
        result, "specific-00", "phi", "pmi"
    ).effective_sample_size == pytest.approx(6.5140709304228945)

    posterior_pmi = _observation(result, "specific-00", "posterior", "pmi")
    posterior_ppmi = _observation(result, "specific-00", "posterior", "ppmi")
    phi_ppmi = _observation(result, "specific-00", "phi", "ppmi")
    background_ppmi = _observation(result, "background", "posterior", "ppmi")
    assert posterior_pmi.value < posterior_ppmi.value
    assert posterior_pmi.scientific_role == "diagnostic"
    assert posterior_ppmi.scientific_role == "confirmatory"
    assert phi_ppmi.scientific_role == "sensitivity"
    assert background_ppmi.topic_role == "background"
    assert background_ppmi.scientific_role == "diagnostic"


def test_weighted_coherence_fails_closed_and_preserves_structural_missingness() -> None:
    """Identity/value drift raises; invalid posterior and zero relevance do not leak."""

    statistics, phi, theta = _fixture()

    with pytest.raises(ValueError, match="identity or values differ"):
        _score(
            replace(
                statistics,
                document_ids=tuple(reversed(statistics.document_ids)),
            ),
            phi,
            theta,
        )
    with pytest.raises(ValueError, match="dictionary identity differs"):
        _score(
            statistics,
            phi,
            theta,
            phi_dictionary_identity=tuple(reversed(DICTIONARY)),
        )
    with pytest.raises(ValueError, match="document identity differs"):
        _score(
            statistics,
            phi,
            theta,
            theta_document_ids=tuple(reversed(DOCUMENT_IDS)),
        )
    with pytest.raises(ValueError, match="topic identity differs"):
        _score(
            statistics,
            phi,
            theta,
            phi_topic_ids=tuple(reversed(TOPICS)),
        )
    with pytest.raises(ValueError, match="matrix shape or type differs"):
        _score(statistics, phi[:-1], theta)
    with pytest.raises(ValueError, match="probability distributions"):
        _score(statistics, phi * 2.0, theta)

    with pytest.raises(ValueError, match="fit corpus identity differs"):
        _score(statistics, phi, theta, fit_vw_lines=tuple(reversed(VW_LINES)))

    invalid_phi = phi.copy()
    invalid_phi[0] = 0.0
    invalid_phi /= invalid_phi.sum(axis=0, keepdims=True)
    invalid = _score(statistics, invalid_phi, theta)
    assert invalid.status == INVALID
    assert invalid.reason == "nonpositive_or_nonfinite_posterior_mixture"
    assert invalid.observations == ()

    nonfinite_theta = theta.copy()
    nonfinite_theta[19, 0] = np.nan
    nonfinite = _score(statistics, phi, nonfinite_theta)
    assert nonfinite.status == INVALID
    assert nonfinite.reason == "nonpositive_or_nonfinite_posterior_mixture"
    assert nonfinite.observations == ()
    with pytest.raises(ValueError, match="fit corpus identity differs"):
        _score(
            statistics,
            phi,
            nonfinite_theta,
            fit_vw_lines=VW_LINES[:-1] + (VW_LINES[-1] + " a",),
        )

    valid = _score(statistics, phi, theta)
    missing = _observation(valid, "specific-19", "posterior", "ppmi")
    assert missing.status == STRUCTURAL_MISSING
    assert missing.reason == "zero_relevance"
    assert missing.value is None
    assert missing.effective_sample_size is None
    assert missing.positive_weight_occurrence_pair_count == 0
    assert missing.unordered_distinct_type_pair_count == 0


LEGACY_WORDS = ("a", "x", "b", "c") + tuple(
    f"reservoir-{index:02d}" for index in range(21)
)
LEGACY_DICTIONARY = tuple(("@word", word) for word in LEGACY_WORDS)
LEGACY_LINES = (
    "short |@word a x a b",
    "distance-9 |@word a " + " ".join(("oov",) * 8) + " x",
    "distance-10 |@word a " + " ".join(("oov",) * 9) + " x",
    "distance-11 |@word a " + " ".join(("oov",) * 10) + " x",
    "background |@word c c",
)
LEGACY_DOCUMENT_IDS = (
    "short",
    "distance-9",
    "distance-10",
    "distance-11",
    "background",
)


def _legacy_fixture() -> tuple[object, np.ndarray, np.ndarray]:
    statistics = build_weighted_pair_statistics(
        LEGACY_LINES, LEGACY_DICTIONARY, main_modality="@word"
    )
    phi = np.zeros((len(LEGACY_DICTIONARY), 21), dtype=np.float64)
    for topic_index in range(21):
        phi[4 + topic_index, topic_index] = 1.0
    phi[(4, 0, 1), 0] = (0.6, 0.1, 0.3)
    phi[(5, 0, 1, 2), 1] = (0.6, 0.1, 0.1, 0.2)
    phi[(24, 3), 20] = (0.8, 0.2)
    theta = np.zeros((21, len(LEGACY_LINES)), dtype=np.float64)
    theta[[0, 1, 20]] = 1.0 / 3.0
    return statistics, phi, theta


def _score_legacy(statistics: object, phi: object, theta: object, **changes: object):
    arguments = {
        "fit_vw_lines": LEGACY_LINES,
        "phi": phi,
        "phi_dictionary_identity": LEGACY_DICTIONARY,
        "phi_topic_ids": TOPICS,
        "theta_fit": theta,
        "theta_topic_ids": TOPICS,
        "theta_document_ids": LEGACY_DOCUMENT_IDS,
        "specific_topic_ids": SPECIFIC_TOPICS,
        "background_topic_ids": BACKGROUND_TOPICS,
        "theta_num_document_passes": 10,
        "theta_reuse_theta": False,
    }
    arguments.update(changes)
    return score_legacy_coherence(statistics, **arguments)


def test_legacy_coherence_matches_composite_hand_calculated_oracle() -> None:
    """All six metrics preserve their distinct positions and aggregation units."""

    statistics, phi, theta = _legacy_fixture()
    result = _score_legacy(statistics, phi, theta)

    assert result.schema_version == "intracoh-legacy-coherence-1"
    assert result.status == VALID
    assert result.reason is None
    assert len(result.observations) == 106
    assert tuple(row.metric for row in result.observations[:5]) == (
        "semantic_l2",
        "semantic_cos",
        "semantic_var",
        "published_toplen",
        "topicnet_segment_toplen",
    )
    expected = {
        "semantic_l2": (0.26516504294495535, 4, "minimize"),
        "semantic_cos": (0.9208203932499369, 4, "maximize"),
        "semantic_var": (0.015625, 1, "minimize"),
        "published_toplen": (19.0 / 7.0, 7, "maximize"),
        "topicnet_segment_toplen": (2.0, 4, "maximize"),
    }
    for row in result.observations[:5]:
        value, support, direction = expected[row.metric]
        assert row.level == "topic"
        assert row.topic_id == SPECIFIC_TOPICS[0]
        assert row.topic_role == "specific"
        assert row.scientific_role == "confirmatory"
        assert row.status == VALID
        assert row.reason is None
        assert row.direction == direction
        assert row.value == pytest.approx(value)
        assert row.support_count == support

    missing = result.observations[10]
    assert (missing.topic_id, missing.metric) == (SPECIFIC_TOPICS[2], "semantic_l2")
    assert missing.status == STRUCTURAL_MISSING
    assert missing.reason == "no_eligible_units"
    assert missing.value is None
    assert missing.support_count == 0
    assert result.observations[12].value == pytest.approx(0.0)
    assert result.observations[12].support_count == 1

    background = result.observations[-6:-1]
    assert {row.topic_id for row in background} == {"background"}
    assert {row.topic_role for row in background} == {"background"}
    assert {row.scientific_role for row in background} == {"diagnostic"}
    assert tuple(row.support_count for row in background) == (1, 1, 1, 1, 1)
    focon = result.observations[-1]
    assert (
        focon.level,
        focon.topic_id,
        focon.topic_role,
        focon.metric,
        focon.scientific_role,
        focon.direction,
    ) == ("model", None, None, "focon", "confirmatory", "minimize")
    assert focon.status == VALID
    assert focon.value == pytest.approx(0.5)
    assert focon.support_count == 4


def test_legacy_coherence_fails_closed_and_preserves_missingness() -> None:
    """Identity/matrix drift raises, while required normalizations invalidate."""

    statistics, phi, theta = _legacy_fixture()

    with pytest.raises(ValueError, match="identity or values differ"):
        _score_legacy(
            replace(statistics, document_ids=tuple(reversed(LEGACY_DOCUMENT_IDS))),
            phi,
            theta,
        )
    with pytest.raises(ValueError, match="dictionary identity differs"):
        _score_legacy(
            statistics,
            phi,
            theta,
            phi_dictionary_identity=tuple(reversed(LEGACY_DICTIONARY)),
        )
    with pytest.raises(ValueError, match="topic identity differs"):
        _score_legacy(statistics, phi, theta, theta_topic_ids=tuple(reversed(TOPICS)))
    with pytest.raises(ValueError, match="document identity differs"):
        _score_legacy(
            statistics,
            phi,
            theta,
            theta_document_ids=tuple(reversed(LEGACY_DOCUMENT_IDS)),
        )
    with pytest.raises(ValueError, match="matrix shape or type differs"):
        _score_legacy(statistics, phi[:-1], theta)
    with pytest.raises(ValueError, match="matrix shape or type differs"):
        _score_legacy(statistics, phi, theta[:, :-1])
    with pytest.raises(ValueError, match="probability distributions"):
        _score_legacy(statistics, phi * 2.0, theta)
    with pytest.raises(ValueError, match="fit corpus identity differs"):
        _score_legacy(
            statistics, phi, theta, fit_vw_lines=tuple(reversed(LEGACY_LINES))
        )
    with pytest.raises(ValueError, match="num_document_passes"):
        _score_legacy(statistics, phi, theta, theta_num_document_passes=9)
    with pytest.raises(ValueError, match="reuse_theta"):
        _score_legacy(statistics, phi, theta, theta_reuse_theta=True)

    zero_lexical = phi.copy()
    zero_lexical[4, 0] += zero_lexical[0, 0]
    zero_lexical[5, 1] += zero_lexical[0, 1]
    zero_lexical[0] = 0.0
    invalid_lexical = _score_legacy(statistics, zero_lexical, theta)
    assert invalid_lexical.schema_version == "intracoh-legacy-coherence-1"
    assert invalid_lexical.status == INVALID
    assert invalid_lexical.reason == "nonpositive_or_nonfinite_lexical_normalization"
    assert invalid_lexical.observations == ()

    nonfinite_lexical = phi.copy()
    nonfinite_lexical[0, 2] = np.nan
    invalid_nonfinite_lexical = _score_legacy(
        statistics, nonfinite_lexical, theta
    )
    assert invalid_nonfinite_lexical.status == INVALID
    assert (
        invalid_nonfinite_lexical.reason
        == "nonpositive_or_nonfinite_lexical_normalization"
    )
    assert invalid_nonfinite_lexical.observations == ()

    zero_posterior = theta.copy()
    zero_posterior[:, -1] = 0.0
    zero_posterior[[0, 1], -1] = 0.5
    invalid_posterior = _score_legacy(statistics, phi, zero_posterior)
    assert invalid_posterior.status == INVALID
    assert invalid_posterior.reason == "nonpositive_or_nonfinite_posterior_mixture"
    assert invalid_posterior.observations == ()

    nonfinite_posterior = theta.copy()
    nonfinite_posterior[2, 0] = np.nan
    invalid_nonfinite_posterior = _score_legacy(
        statistics, phi, nonfinite_posterior
    )
    assert invalid_nonfinite_posterior.status == INVALID
    assert (
        invalid_nonfinite_posterior.reason
        == "nonpositive_or_nonfinite_posterior_mixture"
    )
    assert invalid_nonfinite_posterior.observations == ()


CV_WORDS = tuple(f"word-{index:03d}" for index in range(100))
CV_DICTIONARY = tuple(("@word", word) for word in CV_WORDS)
CV_LINES = (
    "d109 |@word " + " ".join(CV_WORDS + CV_WORDS[:9]),
    "d110 |@word " + " ".join(CV_WORDS[:50] + ("oov",) * 60),
    "d111 |@word " + " ".join(CV_WORDS[50:] + ("oov",) * 61),
)


def _cv_fixture() -> tuple[object, np.ndarray]:
    statistics = build_weighted_pair_statistics(
        CV_LINES, CV_DICTIONARY, main_modality="@word"
    )
    phi = np.empty((100, 20), dtype=np.float64)
    for topic_index in range(20):
        phi[:, topic_index] = np.roll(
            np.arange(100, 0, -1, dtype=np.float64), 45 + topic_index * 5
        )
    phi /= phi.sum(axis=0, keepdims=True)
    return statistics, phi


def _score_cv(statistics: object, phi: object, **changes: object):
    arguments = {
        "fit_vw_lines": CV_LINES,
        "phi": phi,
        "phi_dictionary_identity": CV_DICTIONARY,
        "phi_topic_ids": SPECIFIC_TOPICS,
        "specific_topic_ids": SPECIFIC_TOPICS,
    }
    arguments.update(changes)
    return score_cv_coherence(statistics, **arguments)


def test_cv_matches_boolean_npmi_s_one_set_oracle_for_all_profiles() -> None:
    """Exact C_v keeps off-topic global-profile coordinates zero in S_one_set."""

    statistics, phi = _cv_fixture()
    background_phi = np.column_stack((phi, phi[:, 0]))
    result = score_cv_coherence(
        statistics,
        fit_vw_lines=CV_LINES,
        phi=background_phi,
        phi_dictionary_identity=CV_DICTIONARY,
        phi_topic_ids=TOPICS,
        specific_topic_ids=SPECIFIC_TOPICS,
        background_topic_ids=BACKGROUND_TOPICS,
    )
    assert result.status == VALID
    assert result.schema_version == "intracoh-roder-cv-1"
    assert len(result.observations) == 84
    expected = (
        0.4974392151193808,
        0.6297384532444952,
        0.8286737119438483,
        0.482643474879175,
    )
    observations = result.observations[:4]
    assert tuple(row.profile_size for row in observations) == (10, 20, 50, 100)
    assert tuple(row.scientific_role for row in observations) == (
        "confirmatory",
        "sensitivity",
        "sensitivity",
        "sensitivity",
    )
    for row, value in zip(observations, expected, strict=True):
        assert row.status == VALID
        assert row.direction == "maximize"
        assert row.value == pytest.approx(value)
    assert all(row.scientific_role == "diagnostic" for row in result.observations[-4:])


def test_cv_respects_document_boundaries_virtual_windows_and_phi_ties() -> None:
    """The 109/110/111 boundary population retains gaps and stable row ties."""

    statistics, phi = _cv_fixture()
    tied = phi.copy()
    tied[:, 0] = 0.01
    result = _score_cv(statistics, tied)

    assert result.audit.window_size == 110
    assert result.audit.fit_document_count == 3
    assert result.audit.short_document_count == 1
    assert result.audit.virtual_document_count == 1
    assert result.audit.sliding_window_count == 3
    assert result.audit.probability_denominator == 4
    assert result.audit.segment_count == 4
    assert result.audit.relevant_vocabulary_size == 100
    tied_top_ten = result.observations[0]
    assert tied_top_ten.status == VALID
    assert tied_top_ten.value == pytest.approx(1.0)


def test_cv_fails_closed_for_identity_value_and_structural_context_drift() -> None:
    """Input drift raises, while impossible C_v contexts remain observations."""

    statistics, phi = _cv_fixture()

    with pytest.raises(ValueError, match="identity or values differ"):
        _score_cv(
            replace(statistics, document_ids=tuple(reversed(statistics.document_ids))),
            phi,
        )
    with pytest.raises(ValueError, match="fit corpus identity differs"):
        _score_cv(statistics, phi, fit_vw_lines=tuple(reversed(CV_LINES)))
    with pytest.raises(ValueError, match="dictionary identity differs"):
        _score_cv(
            statistics,
            phi,
            phi_dictionary_identity=tuple(reversed(CV_DICTIONARY)),
        )
    with pytest.raises(ValueError, match="topic identity differs"):
        _score_cv(statistics, phi, phi_topic_ids=tuple(reversed(SPECIFIC_TOPICS)))
    nonfinite_phi = phi.copy()
    nonfinite_phi[0, 0] = np.nan
    with pytest.raises(ValueError, match="Phi matrix must be finite"):
        _score_cv(statistics, nonfinite_phi)

    zero_rows = tuple(range(10))
    zero_occurrences = Counter({row: 0.5 for row in zero_rows})
    zero_cooccurrences = Counter(
        {
            (left, right): 0.25 - 1e-12
            for left in zero_rows
            for right in zero_rows
            if left <= right
        }
    )
    assert model_coherence._cv_value(
        zero_rows, zero_rows, zero_occurrences, zero_cooccurrences, 1
    ) == (STRUCTURAL_MISSING, "zero_or_nonfinite_set_vector", None)

    extended_dictionary = CV_DICTIONARY + (("@word", "unseen"),)
    extended_lines = tuple(line.replace("d", "x", 1) for line in CV_LINES)
    extended_statistics = build_weighted_pair_statistics(
        extended_lines, extended_dictionary, main_modality="@word"
    )
    extended_phi = np.zeros((101, 20), dtype=np.float64)
    extended_phi[100] = 2.0
    extended_phi[:-1] = 1.0
    extended_phi /= extended_phi.sum(axis=0, keepdims=True)
    nonfinite = score_cv_coherence(
        extended_statistics,
        fit_vw_lines=extended_lines,
        phi=extended_phi,
        phi_dictionary_identity=extended_dictionary,
        phi_topic_ids=SPECIFIC_TOPICS,
        specific_topic_ids=SPECIFIC_TOPICS,
    ).observations[0]
    assert nonfinite.status == STRUCTURAL_MISSING
    assert nonfinite.reason == "nonfinite_context_vector"


STANDARD_WORDS = tuple(f"standard-{index:03d}" for index in range(100))
STANDARD_DICTIONARY = tuple(("@word", word) for word in STANDARD_WORDS)
STANDARD_LINES = (
    "long |@word "
    + " ".join(STANDARD_WORDS[:5] + ("oov",) + STANDARD_WORDS[5:]),
    "short |@word " + " ".join(STANDARD_WORDS[:2]),
)


def _standard_fixture() -> tuple[object, np.ndarray]:
    statistics = build_weighted_pair_statistics(
        STANDARD_LINES, STANDARD_DICTIONARY, main_modality="@word"
    )
    phi = np.full((100, 21), 0.01, dtype=np.float64)
    return statistics, phi


def _score_standard(statistics: object, phi: object, **changes: object):
    arguments = {
        "fit_vw_lines": STANDARD_LINES,
        "phi": phi,
        "phi_dictionary_identity": STANDARD_DICTIONARY,
        "phi_topic_ids": TOPICS,
        "specific_topic_ids": SPECIFIC_TOPICS,
        "background_topic_ids": BACKGROUND_TOPICS,
    }
    arguments.update(changes)
    return score_standard_coherence(statistics, **arguments)


def _standard_observation(
    result: object, topic_id: str, profile_size: int, metric: str
):
    return next(
        row
        for row in result.observations
        if (row.topic_id, row.profile_size, row.metric)
        == (topic_id, profile_size, metric)
    )


def test_standard_coherence_matches_all_profile_population_oracles() -> None:
    """Stable top words retain exact windows, OOV gaps, tails, and UMass order."""

    statistics, phi = _standard_fixture()
    result = _score_standard(statistics, phi)

    assert result.status == VALID
    assert result.schema_version == "intracoh-standard-coherence-1"
    assert len(result.observations) == 252
    assert result.audit.window_size == 10
    assert result.audit.fit_document_count == 2
    assert result.audit.eligible_document_count == 1
    assert result.audit.short_document_count == 1
    assert result.audit.eligible_occurrence_pair_count == 814
    assert result.audit.probability_denominator == 1628
    assert result.audit.relevant_vocabulary_size == 100

    expected = {
        10: (44, 3.379309918324337, 0.3167444323664484, 19.81358616378663),
        20: (130, 2.8008119882815934, 0.2625215280145997, 106.4569837337798),
        50: (400, 2.4835994410269926, 0.2327890350950111, 782.2754847797264),
        100: (814, 2.4953952964611568, 0.23389466660679137, 3294.9340143095283),
    }
    for profile_size, (pair_support, pmi, npmi, umass) in expected.items():
        pmi_row = _standard_observation(
            result, SPECIFIC_TOPICS[0], profile_size, "uci_pmi"
        )
        npmi_row = _standard_observation(
            result, SPECIFIC_TOPICS[0], profile_size, "npmi"
        )
        umass_row = _standard_observation(
            result, SPECIFIC_TOPICS[0], profile_size, "umass"
        )
        assert (pmi_row.support_count, npmi_row.support_count) == (
            pair_support,
            pair_support,
        )
        assert umass_row.support_count == profile_size * (profile_size - 1) // 2
        assert pmi_row.value == pytest.approx(pmi)
        assert npmi_row.value == pytest.approx(npmi)
        assert umass_row.value == pytest.approx(umass)
        assert pmi_row.scientific_role == "diagnostic"
        expected_role = "confirmatory" if profile_size == 10 else "sensitivity"
        assert npmi_row.scientific_role == expected_role
        assert umass_row.scientific_role == expected_role
        assert {pmi_row.direction, npmi_row.direction, umass_row.direction} == {
            "maximize"
        }
    assert all(
        row.scientific_role == "diagnostic"
        for row in result.observations
        if row.topic_role == "background"
    )


def test_standard_coherence_fails_closed_and_marks_missing_pair_support() -> None:
    """Identity and Phi drift raise; fewer than two observed pairs stay missing."""

    statistics, phi = _standard_fixture()
    tail_first = phi.copy()
    tail_first[:, 0] = 0.0001
    tail_first[(0, *range(91, 100)), 0] = 0.0991
    result = _score_standard(statistics, tail_first)
    for metric in ("uci_pmi", "npmi"):
        missing = _standard_observation(result, SPECIFIC_TOPICS[0], 10, metric)
        assert missing.status == STRUCTURAL_MISSING
        assert missing.reason == "insufficient_valid_pairs"
        assert missing.value is None
        assert missing.support_count == 0

    with pytest.raises(ValueError, match="fit corpus identity differs"):
        _score_standard(
            statistics, phi, fit_vw_lines=tuple(reversed(STANDARD_LINES))
        )
    with pytest.raises(ValueError, match="dictionary identity differs"):
        _score_standard(
            statistics,
            phi,
            phi_dictionary_identity=tuple(reversed(STANDARD_DICTIONARY)),
        )
    with pytest.raises(ValueError, match="topic identity differs"):
        _score_standard(statistics, phi, phi_topic_ids=tuple(reversed(TOPICS)))
    nonfinite_phi = phi.copy()
    nonfinite_phi[0, 0] = np.nan
    with pytest.raises(ValueError, match="Phi matrix must be finite"):
        _score_standard(statistics, nonfinite_phi)
