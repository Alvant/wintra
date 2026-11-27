"""Reproduce the two LLM2 agreement panels and the NPMI model-selection table."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from ..lib.method_contract import CANDIDATE_IDS, SEEDS
from ..lib.ranks import _unit_ranks
from ..lib.statistical_integration import BOOTSTRAP_MAX_ATTEMPTS, BOOTSTRAP_REPLICAS
from ..lib.topic_agreement import model_selection_gap, paired_model_scores
from ..lib.topic_export import export
from ..lib.topic_snapshot import (
    ChainVariant, DATASETS, _chain_block, load_topic_a_sums,
)


def metric_matrix(rows, dataset, data):
    """Align all 29 oriented model scores on the frozen model axis."""
    directions = dict(zip(data.metrics, np.where(data.directions > 0, "maximize", "minimize")))
    directions.update(legacy_focon="minimize", negative_validation_perplexity="minimize")
    metrics = tuple(directions)
    expected = pd.MultiIndex.from_tuples(
        [(dataset, cfg, seed, metric) for cfg, seed in data.models for metric in metrics],
        names=["dataset", "configuration", "seed", "metric"])
    rows = rows.set_index(expected.names)
    if not rows.index.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Incomplete or unexpected model metrics in {dataset}")
    rows = rows.loc[expected]
    orientation = rows.index.get_level_values("metric").map(directions)
    values = rows["value"].to_numpy() * np.where(orientation == "maximize", 1, -1)
    if (not np.isfinite(values).all() or not np.array_equal(rows["direction"], orientation)
            or not np.array_equal(rows["oriented_value"], values)):
        raise ValueError(f"Invalid value or direction in {dataset} model metrics")
    return metrics, values.reshape(len(data.models), len(metrics))


def grid_dataset(grid, dataset, data):
    """Reduce each run on the published topic/document axes and sampling frame."""
    frame = data.variants["llm2"]
    documents = {doc: i for i, doc in enumerate(frame.document_ids)}
    coherence = np.empty_like(data.coherence)
    sums, counts, own, models = [], [], [], []
    expected = pd.MultiIndex.from_product([data.topics, data.metrics], names=["topic", "metric"])
    directions = np.tile(np.where(data.directions > 0, "maximize", "minimize"), len(data.topics))
    for i, (cfg, seed) in enumerate(data.models):
        directory = grid / dataset / cfg / str(seed) / "result"
        model = pd.read_csv(directory / "model-metrics.csv", float_precision="round_trip")
        topics = pd.read_csv(directory / "topic-metrics.csv", float_precision="round_trip")
        for rows in (model, topics):
            identities = rows[["dataset", "configuration", "seed"]].drop_duplicates()
            if list(identities.itertuples(index=False, name=None)) != [(dataset, cfg, seed)]:
                raise ValueError(f"Metric rows do not match {directory}")
        models.append(model)
        topics = topics.set_index(expected.names)
        if not expected.sort_values().equals(topics.index.sort_values()):
            raise ValueError(f"Topic or metric identities differ in {directory}")
        topics = topics.loc[expected]
        if not np.array_equal(topics["direction"], directions):
            raise ValueError(f"Topic metric directions differ in {directory}")
        coherence[i] = topics["value"].to_numpy().reshape(coherence.shape[1:])
        np.testing.assert_allclose(coherence[i].mean(axis=0),
                                   model.set_index("metric").loc[list(data.metrics), "value"],
                                   atol=1e-12, rtol=1e-12)
        item = json.loads((directory / "llm2.json").read_bytes())
        identity = item["dataset"], item["configuration"], item["seed"], item["extractor"]
        if identity != (dataset, cfg, seed, "llm"):
            raise ValueError(f"Unexpected chain extraction in {directory}")
        affinities = {}
        numerators, denominators = _chain_block(
            item, data.topics, documents, {}, frame.document_ids, affinities)
        a = np.zeros(numerators.shape)
        for (doc, topic), value in affinities.items():
            a[documents[doc], data.topics.index(topic)] = value
        sums.append(numerators)
        counts.append(denominators)
        own.append(csr_matrix(a))
    variant = ChainVariant(frame.document_ids, frame.population_size,
                           hstack(sums, format="csr"), hstack(counts, format="csr"))
    return (replace(data, coherence=coherence, variants={"llm2": variant}),
            hstack(own, format="csr"), pd.concat(models))


def compare(actual, reference, keys, columns):
    actual = actual.set_index(keys).sort_index()
    reference = reference.set_index(keys).sort_index()
    if not actual.index.is_unique or not reference.index.is_unique or not actual.index.equals(reference.index):
        raise ValueError(f"Different table coordinates for {keys}")
    differences = {}
    for col in columns:
        left, right = actual[col], reference[col]
        if pd.api.types.is_numeric_dtype(right):
            match = np.isclose(left, right, atol=1e-10, rtol=1e-10, equal_nan=True)
        else:
            match = left.fillna("").eq(right.fillna(""))
        differences[col] = int((~match).sum())
    return differences


def reproduce(inputs, output, grid, full, batch_size):
    if grid is None:
        frozen = pd.read_csv(inputs / "model-metrics.csv", float_precision="round_trip")
        if set(frozen["dataset"]) != set(DATASETS):
            raise ValueError("Unexpected corpus roster in model-metrics.csv")
    else:
        expected = {grid / ds / cfg / str(seed) / "result"
                    for ds in DATASETS for cfg in CANDIDATE_IDS for seed in SEEDS}
        found = set(grid.glob("*/*/*/result"))
        if found != expected:
            missing = sorted(str(path.relative_to(grid)) for path in expected - found)
            extra = sorted(str(path.relative_to(grid)) for path in found - expected)
            raise ValueError(f"Grid has {len(missing)} missing and {len(extra)} unexpected results. "
                             f"First missing: {missing[:3]}. First unexpected: {extra[:3]}")
    selections, model_rows, means, bootstrap = [], [], [], []

    def read_dataset(dataset, data):
        if grid is None:
            own = load_topic_a_sums(dataset, data, inputs)
            rows = frozen[frozen.dataset == dataset]
        else:
            data, own, rows = grid_dataset(grid, dataset, data)
        metrics, values = metric_matrix(rows, dataset, data)
        paired = paired_model_scores(dataset, data)
        selections.append(model_selection_gap(dataset, data, paired=paired))
        metric_ranks = _unit_ranks(values.T, np.ones_like(values.T, dtype=bool))
        point, draws = [_unit_ranks(x, np.ones_like(x, dtype=bool)) @ metric_ranks.T for x in paired]
        means.append(point)
        bootstrap.append(draws)
        add_correlations(dataset, metrics, point, draws)
        if dataset == DATASETS[-1]:
            add_correlations("cross-dataset", metrics, np.mean(means, axis=0), np.mean(bootstrap, axis=0))
        return data, own

    def add_correlations(dataset, metrics, point, draws):
        quantiles = np.quantile(draws, [.025, .5, .975], axis=0).T
        for metric, rho, (lower, median, upper) in zip(metrics, point, quantiles):
            model_rows.append(dict(dataset=dataset, metric=metric, rho=rho, lower=lower,
                                   median=median, upper=upper, attempts=len(draws)))

    export(DATASETS, output, BOOTSTRAP_REPLICAS if full else 0,
           BOOTSTRAP_MAX_ATTEMPTS if full else 0, batch_size, inputs,
           reader=read_dataset, primary_only=not full)

    model = pd.DataFrame(model_rows)
    selection = pd.DataFrame(selections)
    model.to_csv(output / "model-correlations-llm2.csv", index=False)
    selection.to_csv(output / "model-selection-gap.csv", index=False)
    published = pd.read_csv(inputs / "correlations.csv").query("section == 'llm' and threshold == 2")
    topic = pd.read_csv(output / "topic-agreement-summary.csv")
    topic_reference = pd.read_csv(inputs / "topic-agreement-summary.csv")
    topic_columns = ["estimate", "q1_models", "q3_models", "n_corpora", "n_models", "n_model_topics"]
    if full:
        topic_columns += ["n_attempts", "n_available", "n_used", "lower95", "upper95"]
    else:
        topic_reference = topic_reference.query("variant == 'llm2'")
    comparison = {
        "model_correlations": compare(model, published, ["dataset", "metric"],
                                      ["rho", "lower", "median", "upper", "attempts"]),
        "model_selection": compare(selection, pd.read_csv(inputs / "model-selection-gap.csv"),
                                   ["dataset"], list(selection.columns[1:])),
        "topic_summary": compare(topic, topic_reference, ["dataset", "variant", "min_docs", "metric"],
                                 topic_columns),
    }
    topic_tables = {
        "models": ["dataset", "variant", "min_docs", "configuration", "seed", "metric"],
        "topics": ["dataset", "variant", "configuration", "seed", "topic"],
        "components": ["dataset", "variant", "level", "metric", "component"],
        "weighting": ["dataset", "variant", "metric"],
    }
    if full:
        topic_tables["formal"] = ["variant", "family", "first_metric", "second_metric"]
    for name, keys in topic_tables.items():
        filename = f"topic-agreement-{name}.csv"
        calculated = pd.read_csv(output / filename)
        reference = pd.read_csv(inputs / filename)
        if not full:
            reference = reference.query("variant == 'llm2'")
        columns = [col for col in calculated if col not in keys]
        if name == "components" and not full:
            columns = ["estimate"]
        comparison[f"topic_{name}"] = compare(calculated, reference, keys, columns)
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    best_model = model.query("dataset == 'cross-dataset'").nlargest(1, "rho").iloc[0]
    best_topic = topic.query("dataset == 'overall' and variant == 'llm2' and min_docs == 1").nlargest(1, "estimate").iloc[0]
    print(f"Across models: {best_model.metric} {best_model.rho:+.6f}")
    print(f"Within models: {best_topic.metric} {best_topic.estimate:+.6f} "
          f"({best_topic.n_model_topics}/{len(DATASETS)*len(CANDIDATE_IDS)*len(SEEDS)*20} model-topics)")
    return sum(sum(table.values()) for table in comparison.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("docs/results"),
                        help="published snapshots, own-affinity sums, model scores and reference tables")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for calculated tables")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-topic-bootstrap", action="store_true",
                      help="also run all source topic variants, paired intervals and formal tests")
    mode.add_argument("--grid-dir", type=Path, help="read all 168 result directories from a scored training grid")
    parser.add_argument("--batch-size", type=int, default=64, help="topic bootstrap draws per batch")
    args = parser.parse_args()
    if args.batch_size < 1 or args.output_dir.exists():
        parser.error("provide a positive batch size and a new output directory")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        try:
            differences = reproduce(args.input_dir, stage, args.grid_dir,
                                    args.full_topic_bootstrap, args.batch_size)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            parser.exit(1, f"{parser.prog}: {exc}\n")
        stage.rename(args.output_dir)
    print(f"Published-table comparison: {differences} differing cells (comparison.json)")
    if differences and args.grid_dir is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
