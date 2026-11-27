"""Within-model topic agreement and paired document bootstrap reductions."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.stats import rankdata

from .ranks import _unit_ranks
from .statistical_integration import (
    BOOTSTRAP_MAX_ATTEMPTS,
    BOOTSTRAP_REPLICAS,
    BOOTSTRAP_SEED,
    D250_ANALYSIS_CONTEXT,
    MAXT_QUANTILE,
    _bootstrap_children,
    annotation_sufficiency_weights,
)


@dataclass
class TopicAgreement:
    point_rho: np.ndarray
    point_topics: np.ndarray
    point_reason: np.ndarray
    panel: np.ndarray
    individual: np.ndarray
    formal: np.ndarray
    replica_topics: np.ndarray
    replica_models: np.ndarray
    component_point: np.ndarray | None = None
    component_draws: np.ndarray | None = None
    weighting_rho: np.ndarray | None = None


COMPONENT_METRICS = ("legacy_semantic_cos", "weighted_posterior_npmi")


def _component_groups(metrics, counts):
    """Fix topic and model groups on the original sample in saved roster order."""
    if not np.isfinite(metrics).all() or np.any((counts > 0).sum(axis=1) < 10):
        raise ValueError("Component contrasts require finite coherence and ten supported topics per model")
    if len(metrics) != 24:
        raise ValueError("Model quartiles require the fixed panel of 24 models")
    supported = counts[:, None, :] > 0
    low = np.argsort(np.where(supported, metrics, np.inf), axis=-1, kind="stable")[..., :5]
    high = np.argsort(np.where(supported, metrics, -np.inf), axis=-1, kind="stable")[..., -5:]
    order = np.argsort(metrics.mean(axis=-1), axis=0, kind="stable").T
    return (low, high), (order[:, :6], order[:, -6:])


def _component_contrasts(own, delta, counts, groups):
    """Return paired high-minus-low contrasts by draw, level, metric and component."""
    topic_groups, model_groups = groups
    numerators = np.stack((own, own - delta, delta), axis=-1)
    counts = counts[..., None]
    scores = np.divide(numerators, counts, out=np.full(numerators.shape, np.nan), where=counts > 0)
    # Keep every selected topic and model in the mean, propagating lost support.
    topic_means = []
    for group in topic_groups:
        selected = np.take_along_axis(scores[:, :, None, :, :], group[None, ..., None], axis=3)
        topic_means.append(selected.mean(axis=(1, 3)))
    model_den = counts.sum(axis=2)
    model_num = numerators.sum(axis=2)
    model_scores = np.divide(model_num, model_den, out=np.full(model_num.shape, np.nan), where=model_den > 0)
    model_means = [model_scores[:, group, :].mean(axis=2) for group in model_groups]
    contrasts = np.stack((topic_means[1] - topic_means[0], model_means[1] - model_means[0]), axis=1)
    np.testing.assert_allclose(contrasts[..., 0] - contrasts[..., 1], contrasts[..., 2], rtol=0, atol=1e-12)
    return contrasts


def _replica_correlations(scores, mask, metrics, point_mask, metric_ranks):
    # Fast path for unchanged supports, including every finite-population draw.
    reference = _unit_ranks(scores, mask)
    rho = np.einsum("bmt,mkt->bmk", reference, metric_ranks)
    rows, models = np.nonzero(np.any(mask != point_mask, axis=-1))
    if rows.size:
        changed = mask[rows, models, None, :]
        ranks = _unit_ranks(metrics[models], changed)
        rho[rows, models] = np.einsum("it,ikt->ik", reference[rows, models], ranks)
    rho[mask.sum(axis=-1) < 3] = np.nan
    return np.clip(rho, -1, 1)


def _llm_bootstrap_rng(dataset_index):
    child = np.random.SeedSequence(BOOTSTRAP_SEED).spawn(
        len(D250_ANALYSIS_CONTEXT.primary_dataset_ids)
    )[dataset_index].spawn(3)[2]
    return np.random.Generator(np.random.PCG64(child))


def _llm_bootstrap_weights(rng, n, population, size):
    counts = rng.multinomial(n - 1, np.full(n, 1 / n), size=size)
    return annotation_sufficiency_weights(counts, population)


def paired_model_scores(dataset_id, data):
    """Return full-sample and document-bootstrap LLM2 chain micro-means."""
    variant = data.variants["llm2"]
    n = len(variant.document_ids)
    shape = (n, len(data.models), len(data.topics))
    sums = variant.sums.toarray().reshape(shape).sum(axis=2)
    counts = variant.counts.toarray().reshape(shape).sum(axis=2)
    point = sums.sum(axis=0) / counts.sum(axis=0)
    rng = _llm_bootstrap_rng(D250_ANALYSIS_CONTEXT.primary_dataset_ids.index(dataset_id))
    weights = _llm_bootstrap_weights(rng, n, variant.population_size, BOOTSTRAP_REPLICAS)
    scores = (weights @ sums) / (weights @ counts)
    if not np.isfinite(point).all() or not np.isfinite(scores).all():
        raise ValueError(f"Incomplete paired model scores in {dataset_id}")

    return point, scores


def model_selection_gap(dataset_id, data, *, paired=None):
    """Compare all models with the fixed training NPMI winner in one max-T family."""
    metric = data.metrics.index("weighted_posterior_npmi")
    npmi = data.coherence[:, :, metric].mean(axis=1)
    if not np.isfinite(npmi).all() or np.count_nonzero(npmi == npmi.max()) != 1:
        raise ValueError(f"Expected one finite training NPMI winner in {dataset_id}")
    selected = npmi.argmax()
    point, scores = paired if paired is not None else paired_model_scores(dataset_id, data)
    difference = point - point[selected]
    draws = scores - scores[:, [selected]]
    varying = np.ptp(draws, axis=0) > 0
    # A constant contrast has an exact point interval, including the self contrast.
    if not np.allclose(draws[0, ~varying], difference[~varying], rtol=0, atol=1e-14):
        raise ValueError("Constant bootstrap contrast differs from the observed contrast")
    sd = np.zeros(len(point))
    critical = 0.0
    if varying.any():
        sd[varying] = draws[:, varying].std(axis=0, ddof=1)
        standardized = (draws[:, varying] - difference[varying]) / sd[varying]
        critical = np.quantile(np.abs(standardized).max(axis=1), MAXT_QUANTILE, method="linear")
    best = point.argmax()
    return dict(dataset=dataset_id, selected_configuration=data.models[selected][0],
                selected_seed=data.models[selected][1], selected_npmi=npmi[selected],
                selected_rank=rankdata(-point, method="average")[selected], selected_consistency=point[selected],
                best_configuration=data.models[best][0], best_seed=data.models[best][1],
                best_consistency=point[best], gap_pp=100 * difference.max(),
                lower95_pp=100 * (difference - critical * sd).max(),
                upper95_pp=100 * (difference + critical * sd).max(),
                max_t_critical=critical, n_replicas=len(draws))


def analyze_topic_dataset(
    dataset_id, data, *, llm_attempts=BOOTSTRAP_REPLICAS,
    tfidf_attempts=BOOTSTRAP_MAX_ATTEMPTS, batch_size=64, a_sums=None, primary_only=False,
):
    """Reduce paired draws on fixed models, retaining individual and formal medians.

    Keys are (extractor variant, minimum distinct documents per topic).
    The two coverage sensitivities contain only point estimates. The formal
    panel consists of models with valid point correlations for all metrics.
    Pass document-by-model/topic own-affinity sums to add fixed-group contrasts
    to the primary llm2 result using the same finite-population document draws.
    """
    if batch_size < 1 or min(llm_attempts, tfidf_attempts) < 0:
        raise ValueError("invalid bootstrap size")
    metrics = (data.coherence * np.asarray(data.directions)).transpose(0, 2, 1)
    model_count, metric_count, topic_count = metrics.shape
    common = np.isfinite(metrics).all(axis=1)
    dataset_index = D250_ANALYSIS_CONTEXT.primary_dataset_ids.index(dataset_id)
    results = {}
    llm_keys = ("llm1", "llm2", "llm3", "llm5", "llm10")
    groups_to_analyze = ((("llm2",), llm_attempts),) if primary_only else (
        (llm_keys, llm_attempts), (("tfidf",), tfidf_attempts))
    for keys, attempts in groups_to_analyze:
        variants = [data.variants[key] for key in keys]
        first = variants[0]
        if any(tuple(v.document_ids) != tuple(first.document_ids)
               or v.population_size != first.population_size for v in variants[1:]):
            raise ValueError("paired variants require identical document frames")
        n = len(first.document_ids)
        cached = {}
        for key, variant in zip(keys, variants):
            counts = variant.counts
            den = np.asarray(counts.sum(axis=0)).reshape(model_count, topic_count)
            num = np.asarray(variant.sums.sum(axis=0)).reshape(den.shape)
            support = np.asarray((counts > 0).sum(axis=0)).reshape(den.shape)
            scores = np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)
            for minimum in (1, 2, 5):
                mask = (support >= minimum) & np.isfinite(scores) & common
                metric_ranks = _unit_ranks(metrics, mask[:, None, :])
                reference = _unit_ranks(scores, mask)
                rho = np.clip(np.einsum("mt,mkt->mk", reference, metric_ranks), -1, 1)
                topics = mask.sum(axis=-1)
                reason = np.full(rho.shape, "", dtype="U20")
                reason[~np.isfinite(metric_ranks[:, :, 0])] = "CONSTANT_METRIC"
                reason[~np.isfinite(reference[:, 0])] = "CONSTANT_CONSISTENCY"
                reason[topics < 3] = "TOO_FEW_TOPICS"
                rho[topics < 3] = np.nan
                length = attempts if minimum == 1 else 0
                shape = (length, metric_count)
                results[key, minimum] = TopicAgreement(
                    rho, topics, reason, np.isfinite(rho).all(axis=1),
                    np.full(shape, np.nan), np.full(shape, np.nan),
                    np.empty((length, model_count), dtype=np.uint8),
                    np.empty(shape, dtype=np.uint8),
                )
                if minimum == 1:
                    cached[key] = mask, metric_ranks
            if key == "llm2" and a_sums is not None:
                selected = metrics[:, [data.metrics.index(m) for m in COMPONENT_METRICS], :]
                groups = _component_groups(selected, den)
                own = np.asarray(a_sums.sum(axis=0)).reshape(den.shape)
                result = results[key, 1]
                result.component_point = _component_contrasts(own[None], num[None], den[None], groups)[0]
                result.component_draws = np.empty((attempts, *result.component_point.shape))
                # Change only the model reference: each supported topic receives equal weight.
                model_metrics = selected.mean(axis=2).T
                model_reference = np.nanmean(scores, axis=1)
                result.weighting_rho = (_unit_ranks(model_metrics, np.ones_like(model_metrics, dtype=bool))
                                        @ _unit_ranks(model_reference, np.ones_like(model_reference, dtype=bool)))
        finite_population = keys != ("tfidf",)
        if finite_population:
            rng = _llm_bootstrap_rng(dataset_index)
        else:
            child = _bootstrap_children(D250_ANALYSIS_CONTEXT)[dataset_index]
            rng = np.random.Generator(np.random.PCG64(child))
        for start in range(0, attempts, batch_size):
            stop = min(start + batch_size, attempts)
            size = stop - start
            if finite_population:
                weights = _llm_bootstrap_weights(rng, n, first.population_size, size)
            else:
                draw = rng.integers(0, n, size=(size, n), dtype=np.int64)
                weights = np.bincount(
                    (draw + n * np.arange(size)[:, None]).ravel(), minlength=size * n,
                ).reshape(size, n)
            weights = np.ascontiguousarray(weights.T, dtype=float)
            for key, variant in zip(keys, variants):
                # With the primary threshold of one distinct document, a positive
                # weighted chain count is exactly the eligibility condition.
                den = (variant.counts.T @ weights).T.reshape(size, model_count, topic_count)
                num = (variant.sums.T @ weights).T.reshape(den.shape)
                scores = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
                mask = common & np.isfinite(scores)
                point_mask, metric_ranks = cached[key]
                rho = _replica_correlations(scores, mask, metrics, point_mask, metric_ranks)
                result = results[key, 1]
                if key == "llm2" and a_sums is not None:
                    own = (a_sums.T @ weights).T.reshape(den.shape)
                    result.component_draws[start:stop] = _component_contrasts(own, num, den, groups)
                result.replica_topics[start:stop] = mask.sum(axis=-1)
                result.replica_models[start:stop] = np.isfinite(rho).sum(axis=1)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                    result.individual[start:stop] = np.nanmedian(rho, axis=1)
                if result.panel.any():
                    result.formal[start:stop] = np.median(rho[:, result.panel, :], axis=1)
    return results
