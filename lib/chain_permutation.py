"""Document-stratified random reassignment of LLM labels at minimum length two."""

import csv
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix

from .chain_scores import MINIMUM_COVERAGE, TIE_TOLERANCE
from .ranks import _unit_ranks
from .topic_snapshot import DATASETS

SEED = 20261127
PERMUTATIONS = 999
METRICS = ("weighted_posterior_npmi", "legacy_semantic_cos")


def _document_scores(labels, iv, post, rng, n_draws):
    """Produce each draw's model/topic counts and sums on the same shuffled slots."""
    n_positions, n_models, n_topics = post.shape
    sizes = np.bincount(labels)
    n_chains = len(sizes)
    counts = np.bincount(labels[iv], minlength=n_chains)
    result_shape = (n_draws, n_models, n_topics)
    sums, support = np.zeros(result_shape), np.zeros(result_shape, dtype=int)
    good = (counts > 0) & (counts / sizes >= MINIMUM_COVERAGE)
    has_competitor = good.sum() >= 2
    for start in range(0, n_draws, 64):
        batch = min(64, n_draws - start)
        assignment = np.broadcast_to(labels, (batch, len(labels))).copy()
        random_rows = assignment[int(start == 0):]  # draw zero is the original annotation
        for stratum in (iv, ~iv):
            random_rows[:, stratum] = rng.permuted(random_rows[:, stratum], axis=1)
        if not has_competitor:
            continue
        # CSR rows are (draw, chain), columns are IV positions in document order.
        row = (assignment[:, iv] + np.arange(batch)[:, None] * n_chains).ravel()
        col = np.tile(np.arange(n_positions), batch)
        allocation = csr_matrix((np.ones(row.size), (row, col)), shape=(batch * n_chains, n_positions))
        means = (allocation @ post.reshape(n_positions, -1)).reshape(batch, n_chains, n_models, n_topics)
        means /= np.maximum(counts, 1)[None, :, None, None]
        means[~np.isfinite(means).all(axis=-1)] = -np.inf
        means[:, ~good] = -np.inf
        winners = means.argmax(axis=-1)
        top = np.partition(means, -2, axis=-1)[..., -2:]
        # A tied chain can compete. Exclude only the focal chain itself.
        best_two = np.partition(means, -2, axis=1)[:, -2:]
        other = np.where(means == best_two[:, -1:], best_two[:, :1], best_two[:, -1:])
        rival = np.take_along_axis(other, winners[..., None], axis=-1)[..., 0]
        with np.errstate(invalid="ignore"):
            unique = top[..., 1] - top[..., 0] > TIE_TOLERANCE
        valid = np.isfinite(rival) & unique
        rep, chain, model = np.nonzero(valid)
        topic = winners[rep, chain, model]
        cells = (rep + start, model, topic)
        np.add.at(support, cells, 1)
        np.add.at(sums, cells, top[rep, chain, model, 1] - rival[rep, chain, model])
    return sums, support


def _corpus(dataset, data, inputs, n_draws):
    original = data.variants["llm2"]
    shape = (n_draws, *data.coherence.shape[:2])
    sums, counts = np.zeros(shape), np.zeros(shape, dtype=int)
    n_documents = np.zeros(n_draws, dtype=int)
    for i, (labels, iv, post) in enumerate(inputs):
        rng = np.random.Generator(np.random.PCG64([SEED, DATASETS.index(dataset), i]))
        doc_sums, doc_counts = _document_scores(labels, iv, post, rng, n_draws)
        np.testing.assert_array_equal(doc_counts[0].ravel(), original.counts.getrow(i).toarray()[0])
        np.testing.assert_allclose(doc_sums[0].ravel(), original.sums.getrow(i).toarray()[0], atol=1e-12, rtol=1e-12)
        sums += doc_sums
        counts += doc_counts
        n_documents += (doc_counts.sum(axis=-1) > 0).all(axis=-1)

    npmi, semantic = [data.coherence[..., data.metrics.index(m)] * data.directions[data.metrics.index(m)]
                      for m in METRICS]
    mcounts = counts.sum(axis=-1)
    model = np.divide(sums.sum(axis=-1), mcounts, where=mcounts > 0, out=np.full(mcounts.shape, np.nan))
    mmask = np.isfinite(model) & np.isfinite(npmi.mean(axis=-1))
    model_rho = (_unit_ranks(model, mmask) * _unit_ranks(np.broadcast_to(npmi.mean(axis=-1), model.shape), mmask)).sum(axis=-1)
    model_rho[~mmask.all(axis=-1)] = np.nan  # the paper ranks the full 24-model roster

    topics = np.divide(sums, counts, where=counts > 0, out=np.full(shape, np.nan))
    mask = (counts > 0) & np.isfinite(data.coherence).all(axis=-1)
    rho = (_unit_ranks(topics, mask) * _unit_ranks(np.broadcast_to(semantic, shape), mask)).sum(axis=-1)
    rho[mask.sum(axis=-1) < 3] = np.nan
    valid = np.isfinite(rho)
    return np.column_stack((model_rho, np.nanmedian(rho, axis=-1), mmask.sum(axis=-1),
                            valid.sum(axis=-1), (mask.sum(axis=-1) * valid).sum(axis=-1), n_documents))


def write_chain_permutations(directory, load_inputs):
    """Replay the paper draws from ordered per-document labels, masks and posteriors."""
    start = monotonic()
    results = []
    for dataset in DATASETS:
        results.append(_corpus(dataset, *load_inputs(dataset), PERMUTATIONS + 1))
        print(f"{dataset}: {monotonic()-start:.1f}s elapsed", flush=True)
    values = np.stack(results)
    overall = values.sum(axis=0)
    overall[:, :2] = values[:, :, :2].mean(axis=0)
    if (tuple(np.round(overall[0, :2], 3)) != (.335, .241)
            or tuple(overall[0, 2:]) != (168, 168, 3279, 769)):
        raise ValueError(f"Original annotation does not reproduce the paper: {overall[0]}")

    columns = (*METRICS, "n_models_npmi", "n_models_semantic", "n_model_topics_semantic", "n_docs_all_models")
    with (directory / "chain-permutation-draws.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(("dataset", "draw", *columns))
        for dataset, block in zip((*DATASETS, "overall"), (*values, overall), strict=True):
            for draw, row in enumerate(block):
                table.writerow((dataset, draw, *row[:2], *map(int, row[2:])))
    with (directory / "chain-permutation-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(("dataset", "measure", "observed", "median", "q025", "q975", "minimum", "maximum", "n_finite"))
        for dataset, block in zip((*DATASETS, "overall"), (*values, overall), strict=True):
            for key, series in zip(columns, block.T, strict=True):
                draws = series[1:][np.isfinite(series[1:])]
                table.writerow((dataset, key, series[0], *np.quantile(draws, (.5, .025, .975)),
                                draws.min(), draws.max(), len(draws)))


def export_chain_permutation(directory, input_dir):
    """Export permutations from the research inputs, or a public release archive."""
    try:
        from ..experiments.build_chain_permutation_archive import export_chain_permutation as export
    except ModuleNotFoundError as error:
        if error.name != __package__.rsplit(".", 1)[0] + ".experiments.build_chain_permutation_archive":
            raise
        from pathlib import Path
        from ..experiments.replay_chain_permutations import replay

        archive = Path(input_dir or ".") / "wintra-permutations-v1.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"Place the release archive at {archive}, or use "
                                    "python -m wintra.experiments.replay_chain_permutations --help") from None
        return replay(archive, Path(directory))
    return export(directory, input_dir)
