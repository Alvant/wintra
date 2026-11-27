"""Portable topic-level sufficient statistics and document contributions."""

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .method_contract import CANDIDATE_IDS, SEEDS

DATASETS = ("postnauka", "20ng", "watan-2004", "bbc-news", "scinews", "wos-11967", "ruwiki-good-thematized-2026")

_RESULTS = Path(__file__).resolve().parents[1] / "docs/results"
_VARIANTS = ("llm1", "llm2", "llm3", "llm5", "llm10", "tfidf")


@dataclass(frozen=True)
class ChainVariant:
    document_ids: tuple
    population_size: int
    sums: csr_matrix
    counts: csr_matrix


@dataclass(frozen=True)
class TopicDataset:
    models: tuple
    topics: tuple
    metrics: tuple
    directions: np.ndarray
    coherence: np.ndarray
    variants: dict


def _chain_block(item, topics, documents, aliases, wave_docs, own_sums=None):
    """Reduce chains directly, keeping observed zero deltas in the denominator."""
    sums = np.zeros((len(documents), len(topics)))
    counts = np.zeros(sums.shape, dtype=np.int32)
    item_ids = [aliases.get(d, d) for d in item["document_ids"]]
    if (set(item_ids) != set(wave_docs) or len(item_ids) != len(wave_docs)
            or tuple(item["specific_topic_ids"]) != topics):
        raise ValueError("Chain document or topic identity differs")
    wave_set = set(wave_docs)
    seen = set()
    topic_indices = {t: i for i, t in enumerate(topics)}
    for contribution in item["contributions"]:
        doc = contribution["document_id"]
        doc = aliases.get(doc, doc)
        key = doc, contribution["chain_id"]
        if key in seen or doc not in wave_set:
            raise ValueError(f"Unexpected chain identity: {key}")
        seen.add(key)
        delta = contribution["delta"]
        if contribution["status"] == "VALID":
            if not np.isfinite(delta):
                raise ValueError("Nonfinite valid chain delta")
            topic = contribution["assigned_topic_id"]
            index = documents[doc], topic_indices[topic]
            if own_sums is not None:
                own = contribution["affinity"]
                if not 0 <= own <= 1:
                    raise ValueError("Invalid own-affinity observation")
                own_sums[doc, topic] = own_sums.get((doc, topic), 0.0) + own
            sums[index] += delta
            counts[index] += 1
        elif contribution["status"] != "STRUCTURAL_MISSING" or delta is not None:
            raise ValueError("Invalid chain contribution status or delta")
    retained = item["topics"]
    if tuple(r["topic_id"] for r in retained) != topics:
        raise ValueError("Saved chain topic order differs")
    support = counts.sum(axis=0)
    means = np.divide(sums.sum(axis=0), support, out=np.full(len(topics), np.nan), where=support > 0)
    np.testing.assert_array_equal(support, [r["support_count"] for r in retained])
    np.testing.assert_allclose(means, np.array([r["value"] for r in retained], dtype=float),
                               atol=1e-12, rtol=1e-12)
    if counts.sum() != item["valid_chain_count"] or len(seen) != item["total_chain_count"]:
        raise ValueError("Chain counts differ from saved reductions")
    if counts.sum():
        np.testing.assert_allclose(sums.sum()/counts.sum(), item["chain_micro_mean"], atol=1e-12, rtol=1e-12)
    return csr_matrix(sums), csr_matrix(counts)


def save_topic_snapshot(dataset_id, dataset, directory=None):
    """Write numeric arrays and UTF-8 identifiers in a portable per-corpus NPZ."""
    from tempfile import NamedTemporaryFile

    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_id}")
    destination = Path(directory or _RESULTS) / f"topic-agreement-input-{dataset_id}.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(dataset_id=dataset_id, configurations=[c for c, s in dataset.models],
                  seeds=[s for c, s in dataset.models], topics=dataset.topics, metrics=dataset.metrics,
                  directions=dataset.directions, coherence=dataset.coherence)
    for k in _VARIANTS:
        variant = dataset.variants[k]
        frame = "tfidf" if k == "tfidf" else "llm"
        arrays[frame + "_document_ids"] = variant.document_ids
        arrays[frame + "_population_size"] = variant.population_size
        for name in ("sums", "counts"):
            matrix = getattr(variant, name)
            for component in ("data", "indices", "indptr"):
                arrays[f"{k}_{name}_{component}"] = getattr(matrix, component)
    with NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.chmod(0o644)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_topic_snapshot(dataset_id, directory=None, *, source=None):
    """Load published sufficient statistics without run directories or pickle."""
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_id}")
    path = Path(directory or _RESULTS) / f"topic-agreement-input-{dataset_id}.npz"
    with np.load(source if source is not None else path, allow_pickle=False) as arrays:
        if arrays["dataset_id"].item() != dataset_id:
            raise ValueError("Snapshot corpus identity differs")
        models = tuple(zip(arrays["configurations"].tolist(), arrays["seeds"].tolist(), strict=True))
        topics, metrics = tuple(arrays["topics"].tolist()), tuple(arrays["metrics"].tolist())
        coherence, directions = arrays["coherence"], arrays["directions"]
        if (models != tuple((c, s) for c in CANDIDATE_IDS for s in SEEDS)
                or len(set(topics)) != 20 or len(set(metrics)) != 27
                or coherence.shape != (24, 20, 27) or directions.shape != (27,)
                or not np.isin(directions, (-1, 1)).all()):
            raise ValueError("Snapshot model, topic or metric axes differ")
        variants = {}
        for k in _VARIANTS:
            frame = "tfidf" if k == "tfidf" else "llm"
            documents = tuple(arrays[frame + "_document_ids"].tolist())
            population = int(arrays[frame + "_population_size"])
            shape = (len(documents), len(models) * len(topics))
            matrices = [csr_matrix(tuple(arrays[f"{k}_{n}_{c}"] for c in ("data", "indices", "indptr")),
                                   shape=shape) for n in ("sums", "counts")]
            variants[k] = ChainVariant(documents, population, *matrices)
    return TopicDataset(models, topics, metrics, directions, coherence, variants)


_OWN_SUMS_FILE = "topic-agreement-own-sums.csv.gz"
_OWN_COLUMNS = ("dataset", "configuration", "seed", "document_id", "topic_id", "own_sum")


def load_topic_a_sums(dataset_id, data, directory=None):
    """Align own-affinity sums to the snapshot axes and validate llm2 support."""
    variant = data.variants["llm2"]
    documents = {doc: i for i, doc in enumerate(variant.document_ids)}
    columns = {(cfg, seed, topic): i * len(data.topics) + j
               for i, (cfg, seed) in enumerate(data.models) for j, topic in enumerate(data.topics)}
    counts = variant.counts.toarray()
    sums = np.full(counts.shape, np.nan)
    with gzip.open(Path(directory or _RESULTS) / _OWN_SUMS_FILE, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != _OWN_COLUMNS:
            raise ValueError("Own-affinity input columns differ")
        for corpus, cfg, seed, doc, topic, value in reader:
            if corpus == dataset_id:
                cell = documents[doc], columns[cfg, int(seed), topic]
                own = float(value)
                if np.isfinite(sums[cell]) or not 0 <= own <= counts[cell]:
                    raise ValueError(f"Duplicate or invalid own-affinity sum: {cell}")
                sums[cell] = own
    if not np.array_equal(np.isfinite(sums), counts > 0):
        raise ValueError("Own-affinity support differs from llm2 counts")
    sums = np.nan_to_num(sums)
    competitor = sums - variant.sums.toarray()
    tolerance = 1e-12 * np.maximum(1, counts)
    if not np.all((competitor >= -tolerance) & (competitor <= counts + tolerance)):
        raise ValueError("Competitor-affinity sum outside llm2 support")
    return csr_matrix(sums)
