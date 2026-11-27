"""The public API scores user-provided axes and preserves the paper's estimators."""

import numpy as np
import pytest

try:
    from wintra.lib import model_coherence
except ModuleNotFoundError as error:
    if error.name != "wintra":
        raise
    from work.wintra.lib import model_coherence

score_coherence = model_coherence.score_coherence


@pytest.mark.parametrize("count", [5, 50, 67])
def test_posterior_support_for_all_topics_and_background(count):
    topics = tuple(f"t{i}" for i in range(count))
    phi = np.full((2, count), 0.5)
    theta = np.full((count, 1), 1 / count)
    result = score_coherence(
        phi, ["a", "b"], [["a", "b"]], theta=theta,
        metric="weighted_posterior_npmi", topic_ids=topics, background_topic_ids=topics[1:3],
    )
    assert result.valid_topic_count == result.topic_denominator == count - 2
    assert result.value == pytest.approx(1)
    assert [r.topic_id for r in result.topics] == list(topics)
    assert [r.topic_role for r in result.topics].count("background") == 2
    assert all(r.unordered_distinct_type_pair_count == 1 for r in result.topics)


def test_model_requires_every_specific_topic_and_preserves_tie_order():
    kwargs = dict(phi=[[0.5, 0.5], [0.5, 0.5]], theta=[[0.5], [0.5]],
                  vocabulary=["a", "b"], documents=[["a", "b"]],
                  metric="semantic_cos", topic_ids=["first", "second"])
    assert score_coherence(**kwargs).value is None
    result = score_coherence(**kwargs, background_topic_ids=["first"], specific_topic_ids=["second"])
    assert result.topics[0].value == pytest.approx(1)
    assert result.status == "STRUCTURAL_MISSING"
    assert result.valid_topic_count == 0


@pytest.mark.parametrize("metric", ["uci_pmi", "npmi", "umass", "cv"])
def test_single_profile_with_small_vocabulary_and_no_theta(metric):
    vocabulary = [f"w{i}" for i in range(12)]
    result = score_coherence(np.full((12, 5), 1 / 12), vocabulary,
                             [vocabulary, vocabulary[2:]], metric=metric, top_n=10)
    assert result.status == "VALID"
    assert {r.profile_size for r in result.topics} == {10}


def test_scores_match_the_20_topic_experiment_kernel(tmp_path):
    rng = np.random.default_rng(42)
    phi = rng.dirichlet(np.ones(3), size=20).T
    theta = rng.dirichlet(np.ones(20), size=2).T
    vocabulary = ("a", "b", "c")
    docs = [("b", "a", "c"), ("a", "c")]
    topics = tuple(f"t{i}" for i in range(20))
    lines = tuple(" ".join((str(i), "|@word", *doc)) for i, doc in enumerate(docs))
    identity = tuple(("@word", word) for word in vocabulary)
    stats = model_coherence.build_weighted_pair_statistics(lines, identity, main_modality="@word", scratch_dir=tmp_path)
    existing = model_coherence.score_weighted_coherence(
        stats, fit_vw_lines=lines, phi=phi, phi_dictionary_identity=identity, phi_topic_ids=topics,
        theta_fit=theta, theta_topic_ids=topics, theta_document_ids=stats.document_ids,
        specific_topic_ids=topics, theta_num_document_passes=10, theta_reuse_theta=False,
        scratch_dir=tmp_path,
    )
    expected = tuple(r for r in existing.observations if (r.relevance, r.association) == ("posterior", "npmi"))
    actual = score_coherence(phi, vocabulary, docs, metric="weighted_posterior_npmi", theta=theta, topic_ids=topics)
    assert actual.topics == expected
    assert actual.value == pytest.approx(np.mean([r.value for r in expected]))


def test_focon_is_direct_and_counts_only_adjacent_known_words():
    result = score_coherence([[0.8, 0.2], [0.2, 0.8]], ["a", "b"],
                             [["a", "b", "unknown", "a"]], theta=[[0.5], [0.5]], metric="focon")
    assert result.value == pytest.approx(1.2)
    assert result.support_count == 1
    assert result.topics == ()
    assert result.direction == "minimize"


@pytest.mark.parametrize("metric", ["weighted_phi_npmi", "topicnet_segment_toplen"])
def test_phi_only_metrics_do_not_depend_on_document_topic_mixtures(metric):
    inputs = dict(phi=[[0.75, 0.25], [0.25, 0.75]], vocabulary=["a", "b"],
                  documents=[["a", "b", "a"]], metric=metric)
    expected = score_coherence(**inputs)
    assert expected.status == "VALID"
    assert score_coherence(**inputs, theta=[[0], [1]]) == expected


def test_public_axes_and_token_positions_require_order():
    inputs = dict(phi=[[0.5], [0.5]], vocabulary=["a", "b"], documents=[["a", "b"]],
                  topic_ids=["food"], metric="weighted_phi_npmi")
    expected = score_coherence(**inputs)
    assert score_coherence(**(inputs | dict(vocabulary=np.array(["a", "b"]),
                                           topic_ids=np.array(["food"]),
                                           documents=iter([np.array(["a", "b"])])))) == expected
    for field, unordered in (("vocabulary", {"a", "b"}), ("topic_ids", {"food": 0}),
                             ("documents", {("a", "b")}), ("documents", [{"a", "b"}]),
                             ("documents", ["ab"]), ("documents", "ab")):
        with pytest.raises(TypeError, match="ordered"):
            score_coherence(**(inputs | {field: unordered}))
