"""Replay the paper's observed chain scores and 999 label permutations."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..lib.chain_permutation import PERMUTATIONS, SEED, write_chain_permutations
from ..lib.topic_snapshot import DATASETS, load_topic_snapshot


def _documents(archive, dataset, annotations):
    for i, document in enumerate(annotations):
        with np.load(BytesIO(archive.read(f"{dataset}/documents/{i}.npz")), allow_pickle=False) as arrays:
            labels, iv, post = arrays["chain_indices"], arrays["iv"], arrays["posterior"]
        # Remove singleton chains before shuffling and preserve the original chain order.
        chains = document["chains"]
        retained = np.array([len(c["occurrence_indices"]) >= 2 for c in chains], dtype=bool)
        keep = retained[labels]
        labels = (retained.cumsum() - 1)[labels[keep]].astype(np.int32)
        yield labels, iv[keep], post[keep[iv]]


def replay(archive_path, output):
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest != {"version": 1, "rng": "PCG64", "seed": SEED, "permutations": PERMUTATIONS,
                        "batch_size": 64, "datasets": list(DATASETS)}:
            raise ValueError("Permutation archive version, corpus order or RNG settings differ")

        def load_inputs(dataset):
            data = load_topic_snapshot(dataset, source=BytesIO(archive.read(f"{dataset}/topic-snapshot.npz")))
            documents = json.loads(archive.read(f"{dataset}/annotation.json"))
            if tuple(d["document_id"] for d in documents) != data.variants["llm2"].document_ids:
                raise ValueError(f"Document order differs in {dataset}")
            return data, _documents(archive, dataset, documents)

        output.mkdir(exist_ok=True, parents=True)
        write_chain_permutations(output, load_inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    replay(args.archive, args.output_dir)
