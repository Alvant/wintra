"""Rebuild the paper's candidate model inputs, train, and evaluate one candidate."""

import argparse
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from .lib.data_protocol import canonical_json_bytes
from .lib.method_contract import CANDIDATE_IDS, SEEDS, build_model_method_descriptor, load_method_contract
from .lib.model_bundle import PHASE_A_INPUT_HASH_KEYS, PHASE_A_RUNTIME_PINS, PhaseAModelConfig
from .lib.topic_model_runtime import load_canonical_model_inputs, require_d126_runtime, train_topic_model

SPECS = Path(__file__).resolve().parent / "specs"
CORPORA = json.loads((SPECS / "training-corpora.json").read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def model_documents(dataset, source, spec):
    csv.field_size_limit(sys.maxsize)
    for name in spec["files"]:
        if ".csv" not in name:
            continue
        reader = gzip.open if name.endswith(".gz") else open
        with reader(source / name, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                identifier = row["id"]
                if dataset == "20ng":
                    tokens = ast.literal_eval(row["lemmatized"])
                else:
                    identifier_vw, *fields = row["vw_text"].split(" |")
                    if identifier != identifier_vw:
                        raise ValueError(f"VW row ID differs for {identifier}")
                    tokens = next(field.split()[1:] for field in fields if field.split(None, 1)[0] == "@word")
                yield identifier, f"{identifier} |{spec['modality']} " + " ".join(tokens) + "\n"


def prepare(args):
    from topicnet.cooking_machine import Dataset

    require_d126_runtime(PHASE_A_RUNTIME_PINS)
    spec = CORPORA[args.dataset]
    for name, expected in spec["files"].items():
        if digest(args.source / name) != expected:
            raise ValueError(f"{name} differs from {spec['repo']} at {spec['revision']}")
    if "data/splits.json" in spec["files"]:
        splits = json.loads((args.source / "data/splits.json").read_bytes())
    else:
        with gzip.open(SPECS / f"training-{args.dataset}-splits.json.gz") as stream:
            splits = json.load(stream)
    ids = {identifier for members in splits.values() for identifier in members}
    out = args.output
    out.mkdir(parents=True)
    write_json(out / "splits.json", splits)
    # Keep only offsets in memory when reading the 1 GiB Wikipedia CSV.
    with tempfile.TemporaryFile(dir=out) as rows:
        positions = {}
        for identifier, line in model_documents(args.dataset, args.source, spec):
            if identifier not in ids:
                continue
            if identifier in positions:
                raise ValueError(f"duplicate source ID {identifier}")
            positions[identifier] = rows.tell()
            rows.write(line.encode("utf-8"))
        for split, members in splits.items():
            path = out / f"{split}.vw"
            with path.open("wb") as stream:
                for identifier in members:
                    rows.seek(positions[identifier])
                    stream.write(rows.readline())
            if digest(path) != spec["expected"][path.name]:
                raise ValueError(f"{split} model input differs from the paper")
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        fit = Dataset(str(out / "fit.vw"), internals_folder_path=scratch)
        dictionary = fit.get_dictionary()
        dictionary.filter(min_df=5, max_df_rate=.9, inplace=True)
        native = dictionary._master.get_dictionary(dictionary._name)
        identity = [
            {"class_id": class_id, "token": token}
            for class_id, token in zip(native.class_id, native.token, strict=True)
        ]
        identity_hash = hashlib.sha256(canonical_json_bytes(identity)).hexdigest()
        write_json(out / "dictionary-first.json", {"identity": identity, "identity_sha256": identity_hash})
        if digest(out / "dictionary-first.json") != spec["expected"]["dictionary-first.json"]:
            raise ValueError("fit dictionary identity differs from the paper")
        if args.dataset == "ruwiki-good-thematized-2026":
            # The frozen Wikipedia dictionary corrects BigARTM's float32
            # accumulation of the total fit token mass with an integer count.
            import artm
            with (out / "fit.vw").open("rb") as lines:
                total = sum(len(line.split()) - 2 for line in lines)
            native.token_value[:] = [float(tf) / total for tf in native.token_tf]
            dictionary = artm.Dictionary()
            dictionary.create(native)
        native.ClearField("name")  # BigARTM allocates a fresh handle per process.
        if hashlib.sha256(native.SerializeToString(deterministic=True)).hexdigest() != spec["dictionary_data_sha256"]:
            raise ValueError("native dictionary counts, vocabulary or weights differ from the paper")
        dictionary.save(str(out / "dictionary.dict"))
        (out / "dictionary.dict").rename(out / "dictionary.native")
    write_json(out / "corpus.json", dict(dataset=args.dataset, revision=spec["revision"],
               files={name: digest(out / name) for name in PHASE_A_INPUT_HASH_KEYS}))


def normalized(matrix):
    values = np.ascontiguousarray(matrix, dtype="<f8")
    mass = values.sum(axis=0)
    return np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)


def candidate_config(corpus, configuration, seed):
    """Bind one paper method and seed to the verified corpus."""
    contract = load_method_contract()
    candidate = contract.descriptor["candidate"]
    common = candidate["common"]
    method = next(row for row in candidate["configurations"] if row["id"] == configuration)
    topology = method["topology"]
    specific = tuple(f"topic-{i:02d}" for i in range(topology["specific_topics"]))
    descriptor = build_model_method_descriptor(
        contract, unit_type="CANDIDATE_TRAIN", method_id=configuration, seed=seed,
        specific_topics=len(specific), background_topics=topology["background_topics"],
    )
    return PhaseAModelConfig(
        dataset=corpus["dataset"], unit_type="CANDIDATE_TRAIN", seed=seed,
        num_processors=common["num_processors"], collection_passes=common["collection_passes"],
        num_document_passes=common["num_document_passes"], specific_topic_ids=specific,
        background_topic_ids=("background",) if topology["background_topics"] else (),
        main_modality=CORPORA[corpus["dataset"]]["modality"], input_hashes=corpus["files"],
        runtime_pins=PHASE_A_RUNTIME_PINS, method=descriptor,
    )


def fit_model(args):
    from .lib.model_quality import infer_validation_quality
    from .lib.reference_chains import parse_vw_documents

    corpus = json.loads((args.inputs / "corpus.json").read_bytes())
    dataset = corpus["dataset"]
    config = candidate_config(corpus, args.configuration, args.seed)
    modality = config.main_modality
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        inputs = load_canonical_model_inputs(args.inputs, Path(scratch) / "batches", config)
        adapter = train_topic_model(inputs, config)
        phi = normalized(adapter.get_phi(inputs.dictionary_identity, config.topic_ids))
        theta = normalized(adapter.get_theta("fit", inputs.split_datasets["fit"], config.topic_ids, inputs.split_document_ids["fit"]))
        documents = dict(parse_vw_documents((args.inputs / "validation.vw").read_text().splitlines(), modality))
        inference = infer_validation_quality(adapter._model._model, inputs.split_datasets["validation"].get_batch_vectorizer(),
            documents, [token for _, token in inputs.dictionary_identity], config.topic_ids,
            dictionary=inputs.dictionary, main_modality=modality, num_document_passes=10, reuse_theta=False,
            perplexity_mode="iv-only-d186", scratch_path=scratch)
    np.savez(args.output / "matrices.npz", phi=phi, theta_fit=theta, theta_validation=normalized(inference.theta))
    write_json(args.output / "model.json", dict(dataset=dataset, configuration=args.configuration,
        seed=args.seed, files=corpus["files"], topics=config.topic_ids, specific_topics=config.specific_topic_ids,
        perplexity=inference.perplexity.to_dict()))


def evaluate(args):
    from .lib.chain_scores import score_annotated_chains
    from .lib.model_coherence import (
        build_weighted_pair_statistics, score_cv_coherence, score_legacy_coherence,
        score_standard_coherence, score_weighted_coherence,
    )
    from .lib.model_quality import PerplexityDocumentContribution, ValidationPerplexityResult, score_topic_diversity
    from .lib.model_scores import aggregate_model_scores
    from .lib.reference_chains import parse_vw_documents

    model = json.loads((args.model / "model.json").read_bytes())
    corpus = json.loads((args.inputs / "corpus.json").read_bytes())
    if model["dataset"] != corpus["dataset"] or model["files"] != corpus["files"]:
        raise ValueError("model and corpus identities differ")
    for name, expected in model["files"].items():
        if digest(args.inputs / name) != expected:
            raise ValueError(f"model input hash differs for {name}")
    dataset = model["dataset"]
    modality = CORPORA[dataset]["modality"]
    topics = tuple(model["topics"])
    specific = tuple(model["specific_topics"])
    identity = tuple((r["class_id"], r["token"]) for r in json.loads(
        (args.inputs / "dictionary-first.json").read_bytes())["identity"])
    with np.load(args.model / "matrices.npz", allow_pickle=False) as matrices:
        phi, theta_fit, theta_validation = (matrices[key] for key in ("phi", "theta_fit", "theta_validation"))
    fit_path = args.inputs / "fit.vw"
    args.output.mkdir(parents=True)
    statistics = build_weighted_pair_statistics(fit_path, identity, main_modality=modality, scratch_dir=args.output)
    common = dict(fit_vw_lines=fit_path.read_text().splitlines(True), phi=phi,
                  phi_dictionary_identity=identity, phi_topic_ids=topics, specific_topic_ids=specific,
                  background_topic_ids=topics[len(specific):])
    theta_inputs = dict(theta_fit=theta_fit, theta_topic_ids=topics, theta_document_ids=statistics.document_ids,
                        theta_num_document_passes=10, theta_reuse_theta=False)
    evidence = model["perplexity"]
    evidence["zero_iv_document_ids"] = tuple(evidence["zero_iv_document_ids"])
    evidence["document_contributions"] = tuple(PerplexityDocumentContribution(**row)
                                                for row in evidence["document_contributions"])
    weighted = score_weighted_coherence(statistics, scratch_dir=args.output, **theta_inputs, **common)
    cv = score_cv_coherence(statistics, **common)
    standard = score_standard_coherence(statistics, **common)
    legacy = score_legacy_coherence(statistics, **theta_inputs, **common)
    scores = aggregate_model_scores(ValidationPerplexityResult(**evidence),
        score_topic_diversity(phi, topics, specific), weighted, cv, standard, legacy)
    with (args.output / "topic-metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "configuration", "seed", "topic", "metric", "direction", "value"))
        for result, metric_id in (
            (weighted, lambda r: f"weighted_{r.relevance}_{r.association}"),
            (cv, lambda r: f"roder_cv_top{r.profile_size}"),
            (standard, lambda r: f"standard_{r.metric}_top{r.profile_size}"),
            (legacy, lambda r: f"legacy_{r.metric}"),
        ):
            for row in result.observations:
                if row.topic_role == "specific":
                    writer.writerow((dataset, model["configuration"], model["seed"], row.topic_id,
                                     metric_id(row), row.direction, row.value))
    with (args.output / "model-metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "configuration", "seed", "metric", "direction", "value", "oriented_value"))
        for row in scores.observations:
            if row.metric_id.startswith("topic_diversity_"):
                continue
            oriented = -row.value if row.direction == "minimize" and row.value is not None else row.value
            metric_id = "negative_validation_perplexity" if row.metric_id == "validation_perplexity" else row.metric_id
            writer.writerow((dataset, model["configuration"], model["seed"], metric_id, row.direction, row.value, oriented))
    with ZipFile(args.annotations) as archive:
        annotation_bytes = archive.read(f"{dataset}/annotation.json")
    if hashlib.sha256(annotation_bytes).hexdigest() != CORPORA[dataset]["annotation_sha256"]:
        raise ValueError("annotation differs from the released chains")
    annotation = json.loads(annotation_bytes)
    selected = {row["document_id"]: row for row in annotation}
    documents = []
    chains = []
    columns = []
    validation = parse_vw_documents((args.inputs / "validation.vw").read_text().splitlines(), modality)
    for column, (identifier, tokens) in enumerate(validation):
        if identifier not in selected:
            continue
        row = selected[identifier]
        if hashlib.sha256(canonical_json_bytes(tokens)).hexdigest() != row["canonical_tokens_sha256"]:
            raise ValueError(f"annotation token identity differs for {identifier}")
        documents.append((identifier, tokens))
        columns.append(column)
        chains.extend(dict(chain, document_id=identifier) for chain in row["chains"])
    if len(documents) != len(annotation):
        raise ValueError("annotation population differs")
    agreement = score_annotated_chains(validation_documents=documents, phi=phi,
        phi_dictionary_identity=identity, phi_topic_ids=topics, theta_validation=theta_validation[:, columns],
        theta_topic_ids=topics, theta_document_ids=[doc for doc, _ in documents], specific_topic_ids=specific,
        dataset=dataset, chains=chains, minimum_length=2, allow_singletons=True)
    write_json(args.output / "llm2.json", {
        **agreement.to_dict(), "configuration": model["configuration"], "seed": model["seed"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--dataset", choices=CORPORA, required=True)
    p.add_argument("--source", type=Path, required=True)
    p = commands.add_parser("fit")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--configuration", choices=CANDIDATE_IDS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p = commands.add_parser("score")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    for p in commands.choices.values():
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "fit":
        fit_model(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
