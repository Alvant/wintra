"""Export point and document-bootstrap tables for within-model topic agreement."""

from contextlib import ExitStack
import csv
import gzip
import io
from itertools import combinations
from time import monotonic

import numpy as np

from .statistical_integration import analyze_expanded_metric_inference
from .topic_agreement import COMPONENT_METRICS, analyze_topic_dataset
from .topic_snapshot import DATASETS, load_topic_a_sums, load_topic_snapshot


def quantiles(values, probabilities):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return [None] * len(probabilities)
    return np.quantile(finite, probabilities)


def export(datasets, directory, attempts, tfidf_attempts, batch_size, input_dir, *, reader=None, primary_only=False):
    """Stream model rows and retain only corpus statistics for paired inference."""
    start = monotonic()
    corpora = {}
    metrics = None
    with ExitStack() as stack:
        def writer(name, columns, compressed=False):
            path = directory / f"topic-agreement-{name}.csv"
            if compressed:
                binary = stack.enter_context(gzip.GzipFile(
                    filename=str(path) + ".gz", mode="wb", compresslevel=1, mtime=0))
                stream = stack.enter_context(io.TextIOWrapper(binary, newline="", encoding="utf-8"))
            else:
                stream = stack.enter_context(path.open("w", newline="", encoding="utf-8"))
            table = csv.writer(stream, lineterminator="\n")
            table.writerow(columns)
            return table

        component_rows = {}
        components = writer("components", ["dataset", "variant", "level", "metric", "component",
                            "estimate", "lower95", "upper95", "n_attempts", "n_available", "status"])
        weighting = writer("weighting", ["dataset", "variant", "metric", "estimate"])
        key = ["dataset", "variant", "min_docs"]
        models = writer("models", key + ["configuration", "seed", "model_index", "metric",
                        "direction", "n_topics", "rho", "reason", "formal_panel"])
        summary = writer("summary", key + ["metric", "estimate", "q1_models", "q3_models",
                         "n_corpora", "n_models", "n_model_topics", "point_reason",
                         "n_attempts", "n_available", "n_used", "lower95", "upper95", "interval_reason"])
        if attempts:
            families = writer("formal", ["variant", "family", "first_metric", "second_metric",
                              "estimate", "positive_p", "holm_p", "bootstrap_sd", "lower95",
                              "upper95", "n_attempts", "n_joint", "n_used", "status"])
            selections = writer("attempts", ["variant", "attempt", "joint_available",
                                             "selected_for_formal"], compressed=True)
        for dataset in datasets:
            print(f"Loading {dataset}", flush=True)
            data = load_topic_snapshot(dataset, input_dir)
            if reader is None:
                a_sums = load_topic_a_sums(dataset, data, input_dir)
            else:
                data, a_sums = reader(dataset, data)
            if metrics is None:
                metrics = tuple(data.metrics)
                topics = writer("topics", ["dataset", "variant", "configuration", "seed", "topic",
                                "n_chains", "n_documents", "consistency"] + list(metrics))
                if attempts:
                    model_count = len(data.models)
                    support = writer("replica-support", ["dataset", "variant", "attempt"] +
                                     [f"topics_model_{i}" for i in range(model_count)] +
                                     [f"models_{m}" for m in metrics], compressed=True)
            if tuple(data.metrics) != metrics or (attempts and model_count != len(data.models)):
                raise ValueError("Dataset axes differ")
            print(f"Computing {dataset}", flush=True)
            calculated = analyze_topic_dataset(dataset, data, llm_attempts=attempts,
                                                tfidf_attempts=tfidf_attempts, batch_size=batch_size, a_sums=a_sums,
                                                primary_only=primary_only)
            primary = calculated["llm2", 1]
            component_rows[dataset] = primary.component_point, primary.component_draws, primary.weighting_rho
            for variant, source in data.variants.items():
                if primary_only and variant != "llm2":
                    continue
                counts = np.asarray(source.counts.sum(axis=0)).reshape(data.coherence.shape[:2])
                documents = np.asarray((source.counts > 0).sum(axis=0)).reshape(counts.shape)
                sums = np.asarray(source.sums.sum(axis=0)).reshape(counts.shape)
                for i, (configuration, seed) in enumerate(data.models):
                    for j, topic in enumerate(data.topics):
                        cons = sums[i, j] / counts[i, j] if counts[i, j] else None
                        topics.writerow([dataset, variant, configuration, seed, topic,
                                         int(counts[i, j]), int(documents[i, j]), cons] +
                                        [x if np.isfinite(x) else None for x in data.coherence[i, j]])
            for (variant, minimum), result in calculated.items():
                rho = result.point_rho
                for i, (configuration, seed) in enumerate(data.models):
                    for j, metric in enumerate(metrics):
                        models.writerow([dataset, variant, minimum, configuration, seed, i, metric,
                                         data.directions[j], result.point_topics[i],
                                         rho[i, j] if np.isfinite(rho[i, j]) else None,
                                         result.point_reason[i, j], int(result.panel[i])])
                finite = np.isfinite(rho)
                quartiles = np.array([quantiles(col, [.25, .5, .75]) for col in rho.T], dtype=float).T
                formal_point = (np.median(rho[result.panel], axis=0) if result.panel.any()
                                else np.full(len(metrics), np.nan))
                corpora.setdefault((variant, minimum), []).append((
                    dataset, quartiles, finite.sum(axis=0), result.point_topics @ finite.astype(int),
                    result.individual, formal_point, result.formal))
                if minimum == 1 and attempts:
                    for a, (n_topics, n_models) in enumerate(zip(result.replica_topics, result.replica_models)):
                        support.writerow([dataset, variant, a, *n_topics, *n_models])
            del calculated, data
            print(f"Finished {dataset}, {monotonic()-start:.1f}s elapsed", flush=True)

        if len(datasets) == len(DATASETS):
            component_rows["overall"] = tuple(np.mean(values, axis=0)
                                              for values in zip(*component_rows.values()))
        for scope, (point, samples, rho) in component_rows.items():
            for j, metric in enumerate(COMPONENT_METRICS):
                weighting.writerow([scope, "llm2", metric, rho[j]])
                for i, level in enumerate(("topic", "model")):
                    for k, component in enumerate(("A", "B", "delta")):
                        values = samples[:, i, j, k]
                        available = np.isfinite(values).sum()
                        status = ("POINT_ONLY" if not attempts else "NO_VALID_ATTEMPT" if not available
                                  else "PARTIAL_SUPPORT" if available < attempts else "VALID")
                        components.writerow([scope, "llm2", level, metric, component, point[i, j, k],
                                             *quantiles(values, [.025, .975]), attempts, available, status])

        for (variant, minimum), rows in corpora.items():
            points = np.array([row[1][1] for row in rows])
            draws = np.array([row[4] for row in rows])
            n_attempts = draws.shape[1]
            full = len(datasets) == len(DATASETS)
            use = np.arange(n_attempts)
            if n_attempts and full and variant in ("llm1", "llm2", "llm3", "tfidf"):
                formal_point = np.mean([row[5] for row in rows], axis=0)
                formal_draws = np.mean([row[6] for row in rows], axis=0)
                joint = np.isfinite(formal_draws).all(axis=1)
                inference = analyze_expanded_metric_inference(formal_point, formal_draws, metric_ids=metrics,
                                                             required_replicas=attempts, formal=True)
                selected = np.array(inference["selected_attempt_ids"], dtype=int)
                flags = np.zeros(n_attempts, dtype=bool)
                flags[selected] = True
                for a in range(n_attempts):
                    selections.writerow([variant, a, int(joint[a]), int(flags[a])])
                if variant == "tfidf":
                    use = selected
                coverage = [n_attempts, int(joint.sum()), len(selected)]
                holm = {entry["metric_id"]: entry for entry in inference["holm"]}
                contrasts = {(entry["first_metric_id"], entry["second_metric_id"]): entry
                             for entry in inference["max_t"]}
                for j, metric in enumerate(metrics):
                    h = holm.get(metric, {})
                    families.writerow([variant, "holm", metric, "", formal_point[j],
                                       h.get("positive_one_sided_p"), h.get("holm_p"), "", "", "",
                                       *coverage, inference["status"]])
                for i, j in combinations(range(len(metrics)), 2):
                    c = contrasts.get((metrics[i], metrics[j]), {})
                    families.writerow([variant, "max_t", metrics[i], metrics[j],
                                       formal_point[i]-formal_point[j], "", "", c.get("bootstrap_sd"),
                                       c.get("simultaneous_lower"), c.get("simultaneous_upper"),
                                       *coverage, inference["max_t_status"] if holm else inference["status"]])
            statistics = [(row[0], row[1][1], row[1][0], row[1][2], row[2], row[3], row[4],
                           np.isfinite(row[1][1]).astype(int)) for row in rows]
            if full:
                blank = np.full(len(metrics), np.nan)
                statistics.append(("overall", points.mean(axis=0), blank, blank,
                                   np.sum([r[2] for r in rows], axis=0),
                                   np.sum([r[3] for r in rows], axis=0),
                                   draws.mean(axis=0), np.isfinite(points).sum(axis=0)))
            for scope, point, q1, q3, n_models, n_topics, samples, n_corpora in statistics:
                for j, metric in enumerate(metrics):
                    available = np.isfinite(samples[:, j]).sum()
                    used = samples[use, j]
                    n_used = int(np.isfinite(used).sum())
                    interval = quantiles(used, [.025, .975]) if np.isfinite(point[j]) else [None, None]
                    point_reason = ("" if np.isfinite(point[j]) else
                                    "MISSING_CORPUS" if scope == "overall" else "NO_VALID_MODEL")
                    reason = (point_reason or ("POINT_ONLY" if not n_attempts else
                              "INSUFFICIENT_JOINT_ATTEMPTS" if not len(use) else
                              "NO_VALID_ATTEMPT" if not n_used else ""))
                    summary.writerow([scope, variant, minimum, metric,
                                      *[v if np.isfinite(v) else None for v in (point[j], q1[j], q3[j])],
                                      n_corpora[j], n_models[j], n_topics[j], point_reason,
                                      n_attempts, available, n_used, *interval, reason])
