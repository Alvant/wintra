from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from wintra.lib.topic_agreement import analyze_topic_dataset


def test_tied_topic_ranks_and_last_supporting_document_in_paired_draws():
    # Model A assigns one distinct topic to each document. Model B assigns
    # all topics to every document. A fifth topic lacks one coherence score.
    counts = np.column_stack([np.eye(4), np.ones(4), np.ones((4, 5))])
    score = np.array([0, .5, .5, .25, 1])
    coherence = np.array([[0, 3], [1, 2], [2, 2], [2, 1], [4, np.nan]])
    variant = SimpleNamespace(
        sums=csr_matrix(counts * np.tile(score, 2)), counts=csr_matrix(counts),
        document_ids=list("abcd"), population_size=8,
    )
    data = SimpleNamespace(
        coherence=np.stack([coherence, coherence]), directions=[1, -1],
        variants=dict.fromkeys(("llm1", "llm2", "llm3", "llm5", "llm10", "tfidf"), variant),
    )
    result = analyze_topic_dataset("postnauka", data, llm_attempts=4, tfidf_attempts=20, batch_size=3)
    point = result["tfidf", 1]
    directed = coherence[:4] * [1, -1]

    def independent_rho(topics):
        return [spearmanr(score[topics], column[topics]).statistic for column in directed.T]

    full = independent_rho(np.arange(4))
    np.testing.assert_allclose(point.point_rho, [full, full])
    np.testing.assert_array_equal(result["tfidf", 2].point_topics, [0, 4])
    np.testing.assert_array_equal(result["llm1", 1].replica_topics, np.full((4, 2), 4))
    rng = np.random.default_rng(np.random.SeedSequence(20260825, spawn_key=(0,)))
    lengths = []
    for i, sample in enumerate(rng.integers(0, 4, size=(20, 4))):
        topics = np.unique(sample)
        lengths.append(len(topics))
        np.testing.assert_array_equal(point.replica_topics[i], [len(topics), 4])
        if len(topics) < 3:
            np.testing.assert_array_equal(point.replica_models[i], [1, 1])
            np.testing.assert_allclose(point.individual[i], full)
            assert np.isnan(point.formal[i]).all()
        else:
            median = np.mean([independent_rho(topics), full], axis=0)
            np.testing.assert_allclose(point.formal[i], median, atol=1e-14)
    assert min(lengths) < 3 < max(lengths)


def test_fixed_component_contrasts_keep_missing_selected_topic_and_model_weights():
    from wintra.lib.topic_agreement import _component_contrasts, _component_groups

    model = np.arange(24)[:, None]
    topic = np.arange(12)[None, :]
    coherence = (model + topic)[:, None, :]
    counts = np.broadcast_to(topic + 1, (24, 12)).copy()
    own = (2 * topic + model) / 100 * counts
    delta = (topic - model) / 100 * counts
    groups = _component_groups(coherence, counts)
    # Only the second draw loses topic zero in one model. Its remaining chains
    # still define a model mean, while its original bottom-five mean is missing.
    den = np.stack([counts, counts])
    den[1, 0, 0] = 0
    own = np.where(den > 0, own, 0)
    delta = np.where(den > 0, delta, 0)
    contrasts = _component_contrasts(own, delta, den, groups)[:, :, 0]
    np.testing.assert_allclose(contrasts[0], [[0.14, 0.07, 0.07], [0.18, 0.36, -0.18]])
    assert np.isnan(contrasts[1, 0]).all()
    own_model = own[1].sum(axis=1) / den[1].sum(axis=1)
    delta_model = delta[1].sum(axis=1) / den[1].sum(axis=1)
    expected = [v[-6:].mean() - v[:6].mean() for v in (own_model, own_model - delta_model, delta_model)]
    np.testing.assert_allclose(contrasts[1, 1], expected)
