"""Exact D-126 TopicNet/BigARTM adapter for Phase-A model bundles."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .data_protocol import canonical_json_bytes
from .model_bundle import (
    ModelPassDiagnostic,
    PHASE_A_INPUT_HASH_KEYS,
    PHASE_A_RUNTIME_PINS,
    PhaseAModelConfig,
)
from .method_contract import (
    D151PilotModelMethodDescriptor,
    D198ExternalModelMethodDescriptor,
    FinalReferenceFitModelMethodDescriptor,
    ModelMethodDescriptor,
    load_method_contract,
    validate_d151_pilot_model_method_descriptor,
    validate_d198_external_model_method_descriptor,
    validate_final_reference_fit_model_method_descriptor,
    validate_model_method_descriptor,
)

if TYPE_CHECKING:
    from .topic_phi_regularizers import PhiBank


SPLITS = ("fit", "calibration", "validation")
PIP_CHECK_STDOUT = b"topicnet 0.9.0 requires bigartm, which is not installed.\n"
PROBE_SHA256 = "d262bcec36ed98b9afde0e796cca5c4ecedd6bca632b5a9aaeca73c4af97eae4"
PROBE_SOURCE_SHA256 = "1424cee9d4ed92cced70b43405e5b9f60ba28939afa67a567cb5bc30c7d2bf38"


@dataclass(frozen=True, slots=True)
class CanonicalModelInputs:
    """Canonical dictionary and split datasets retained for one model run."""

    dictionary: object
    dictionary_identity: tuple[tuple[str, str], ...]
    split_datasets: Mapping[str, object]
    split_document_ids: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class NormalizedPhiSnapshot:
    """One immutable normalized Phi snapshot retained for future selectors."""

    pass_number: int
    dictionary_identity: tuple[tuple[str, str], ...]
    topic_ids: tuple[str, ...]
    phi_sha256: str
    _shape: tuple[int, int]
    _values_bytes: bytes

    @property
    def values(self) -> np.ndarray:
        """Return a read-only little-endian float64 view."""

        return np.frombuffer(self._values_bytes, dtype="<f8").reshape(self._shape)


class TopicNetModelAdapter:
    """Expose a trained TopicNet model through the model-bundle boundary."""

    def __init__(
        self,
        topic_model: object,
        main_modality: str,
        method: ModelMethodDescriptor,
        training_diagnostics: tuple[ModelPassDiagnostic, ...],
        phi_snapshots: tuple[NormalizedPhiSnapshot, ...],
    ) -> None:
        if not isinstance(method, ModelMethodDescriptor):
            raise TypeError("method must be an immutable ModelMethodDescriptor")
        self._model = topic_model
        self._main_modality = main_modality
        self._method = method
        self._training_diagnostics = training_diagnostics
        self._phi_snapshots = phi_snapshots

    @property
    def method(self) -> ModelMethodDescriptor:
        return self._method

    @property
    def training_diagnostics(self) -> tuple[ModelPassDiagnostic, ...]:
        return self._training_diagnostics

    @property
    def phi_snapshots(self) -> tuple[NormalizedPhiSnapshot, ...]:
        return self._phi_snapshots

    def get_training_diagnostics(self) -> tuple[ModelPassDiagnostic, ...]:
        return self._training_diagnostics

    def dump_native(self, target: Path) -> None:
        # BigARTM requires the destination itself to be absent.
        target.rmdir()
        self._model._model.dump_artm_model(str(target))

    def get_phi(
        self,
        dictionary_identity: tuple[tuple[str, str], ...],
        topic_ids: tuple[str, ...],
    ) -> np.ndarray:
        frame = self._model.get_phi(
            topic_names=list(topic_ids), class_ids=[self._main_modality]
        )
        observed = tuple((str(a), str(b)) for a, b in frame.index)
        if set(observed) != set(dictionary_identity) or len(observed) != len(
            dictionary_identity
        ):
            raise ValueError("model Phi identity differs from the canonical dictionary")
        if tuple(str(column) for column in frame.columns) != topic_ids:
            raise ValueError("model Phi topic order differs from the configuration")
        return frame.loc[list(dictionary_identity), list(topic_ids)].to_numpy(copy=True)

    def get_theta(
        self,
        split: str,
        dataset: object,
        topic_ids: tuple[str, ...],
        document_ids: tuple[str, ...],
    ) -> np.ndarray:
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        frame = self._model.get_theta(topic_names=list(topic_ids), dataset=dataset)
        if tuple(str(row) for row in frame.index) != topic_ids:
            raise ValueError("model Theta topic order differs from the configuration")
        observed = tuple(str(column) for column in frame.columns)
        if set(observed) != set(document_ids) or len(observed) != len(document_ids):
            raise ValueError(
                f"{split} transformed document identity differs from splits.json"
            )
        return frame.loc[:, list(document_ids)].to_numpy(copy=True)


def require_d126_runtime(runtime_pins: Mapping[str, str]) -> None:
    """Require the exact runtime accepted by D-126."""

    if dict(runtime_pins) != dict(PHASE_A_RUNTIME_PINS):
        raise ValueError("model configuration does not contain the exact D-126 runtime pins")
    if platform.python_version() != PHASE_A_RUNTIME_PINS["python"]:
        raise RuntimeError("scientific runtime pin differs: python")
    for distribution in sorted(set(PHASE_A_RUNTIME_PINS) - {"python"}):
        try:
            observed = version(distribution)
        except PackageNotFoundError:
            raise RuntimeError(
                f"scientific runtime distribution is missing: {distribution}"
            ) from None
        if observed != PHASE_A_RUNTIME_PINS[distribution]:
            raise RuntimeError(f"scientific runtime pin differs: {distribution}")


def audit_scientific_runtime(
    run_command: object | None = None,
) -> Mapping[str, object]:
    """Live-check the scientific pins, accepted pip alias, and tiny probe."""

    require_d126_runtime(PHASE_A_RUNTIME_PINS)
    runner = subprocess.run if run_command is None else run_command
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PIP_NO_CACHE_DIR"] = "1"
    probe_source = (
        Path(__file__).resolve().parents[1]
        / "experiments/probe_topic_model_compatibility.py"
    )
    if _digest(probe_source) != PROBE_SOURCE_SHA256:
        raise RuntimeError("D-126 compatibility probe source differs")
    pip_check = runner(
        [sys.executable, "-m", "pip", "check"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
    )
    if (
        pip_check.returncode != 1
        or pip_check.stdout != PIP_CHECK_STDOUT
        or pip_check.stderr
    ):
        raise RuntimeError("live pip check differs from the accepted TopicNet alias defect")
    probe = runner(
        [sys.executable, str(probe_source)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
    )
    probe_hash = sha256(probe.stdout).hexdigest()
    if probe.returncode != 0 or probe_hash != PROBE_SHA256 or probe.stderr:
        raise RuntimeError("live D-126 compatibility probe differs")
    return {
        "pip_check_returncode": pip_check.returncode,
        "pip_check_sha256": sha256(pip_check.stdout).hexdigest(),
        "pip_check_stderr_sha256": sha256(pip_check.stderr).hexdigest(),
        "probe_returncode": probe.returncode,
        "probe_sha256": probe_hash,
        "probe_stderr_sha256": sha256(probe.stderr).hexdigest(),
        "scientific_pins": dict(PHASE_A_RUNTIME_PINS),
    }


def load_canonical_model_inputs(
    dataset_path: str | Path,
    scratch_path: str | Path,
    config: PhaseAModelConfig,
) -> CanonicalModelInputs:
    """Verify and load one canonical D-128 dataset without copying it to output."""

    require_d126_runtime(config.runtime_pins)
    root = Path(dataset_path)
    scratch = Path(scratch_path)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(f"canonical dataset directory does not exist: {root}")
    if set(config.input_hashes) != set(PHASE_A_INPUT_HASH_KEYS):
        raise ValueError(
            f"input_hashes must contain exactly {PHASE_A_INPUT_HASH_KEYS!r}"
        )
    for filename in PHASE_A_INPUT_HASH_KEYS:
        path = root / filename
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"canonical input is not a regular file: {path}")
        if _digest(path) != config.input_hashes[filename]:
            raise ValueError(f"canonical input hash differs for {filename}")
    if scratch.exists() or scratch.is_symlink():
        raise FileExistsError(f"scratch path already exists: {scratch}")
    if not scratch.parent.is_dir():
        raise FileNotFoundError(f"scratch parent does not exist: {scratch.parent}")

    identity_payload = _read_json(root / "dictionary-first.json")
    if not isinstance(identity_payload, dict) or set(identity_payload) != {
        "identity",
        "identity_sha256",
    }:
        raise ValueError("canonical dictionary identity schema differs")
    raw_identity = identity_payload["identity"]
    if not isinstance(raw_identity, list) or not raw_identity:
        raise ValueError("canonical dictionary identity must be a non-empty array")
    identity: list[tuple[str, str]] = []
    for row in raw_identity:
        if not isinstance(row, dict) or set(row) != {"class_id", "token"}:
            raise ValueError("canonical dictionary identity row schema differs")
        class_id, token = row["class_id"], row["token"]
        if (
            not isinstance(class_id, str)
            or class_id != config.main_modality
            or not isinstance(token, str)
            or not token
        ):
            raise ValueError("canonical dictionary identity row is invalid")
        identity.append((class_id, token))
    if len(set(identity)) != len(identity):
        raise ValueError("canonical dictionary identity contains duplicate rows")
    expected_identity_hash = sha256(canonical_json_bytes(raw_identity)).hexdigest()
    if identity_payload["identity_sha256"] != expected_identity_hash:
        raise ValueError("canonical dictionary identity checksum differs")

    split_payload = _read_json(root / "splits.json")
    if not isinstance(split_payload, dict) or set(split_payload) != set(SPLITS):
        raise ValueError("canonical split inventory schema differs")
    split_ids: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    for split in SPLITS:
        raw_ids = split_payload[split]
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or any(not isinstance(item, str) or not item for item in raw_ids)
            or raw_ids != sorted(set(raw_ids))
            or seen.intersection(raw_ids)
        ):
            raise ValueError("canonical split IDs must be non-empty, sorted, and isolated")
        split_ids[split] = tuple(raw_ids)
        seen.update(raw_ids)
        _validate_vw(root / f"{split}.vw", split_ids[split], config.main_modality)

    scratch.mkdir()
    try:
        native_copy = scratch / "dictionary.dict"
        shutil.copyfile(root / "dictionary.native", native_copy)
        artm = import_module("artm")
        Dataset = getattr(import_module("topicnet.cooking_machine"), "Dataset")
        dictionary = artm.Dictionary()
        dictionary.load(str(native_copy))
        observed_identity = _dictionary_identity(dictionary)
        if observed_identity != tuple(identity):
            raise ValueError("native dictionary differs from its canonical identity")
        datasets = {
            split: Dataset(
                str(root / f"{split}.vw"),
                internals_folder_path=str(scratch / f"{split}-internals"),
            )
            for split in SPLITS
        }
    except BaseException:
        shutil.rmtree(scratch)
        raise
    return CanonicalModelInputs(
        dictionary=dictionary,
        dictionary_identity=tuple(identity),
        split_datasets=datasets,
        split_document_ids=split_ids,
    )


def train_topic_model(
    inputs: CanonicalModelInputs,
    config: PhaseAModelConfig,
    *,
    accepted_good_bank: PhiBank | None = None,
    rejected_bad_bank: PhiBank | None = None,
) -> TopicNetModelAdapter:
    """Construct and train one exact method payload without reinitialization."""

    require_d126_runtime(config.runtime_pins)
    contract = load_method_contract()
    if type(config.method) is FinalReferenceFitModelMethodDescriptor:
        descriptor = validate_final_reference_fit_model_method_descriptor(
            contract, config.method.to_dict()
        )
    elif type(config.method) is D151PilotModelMethodDescriptor:
        descriptor = validate_d151_pilot_model_method_descriptor(
            contract, config.method.to_dict()
        )
    elif type(config.method) is D198ExternalModelMethodDescriptor:
        descriptor = validate_d198_external_model_method_descriptor(
            contract, config.method.to_dict()
        )
    elif type(config.method) is ModelMethodDescriptor:
        descriptor = validate_model_method_descriptor(
            contract, config.method.to_dict()
        )
    else:
        raise TypeError("unsupported model method descriptor type")
    method = descriptor.payload
    _validate_banks(
        inputs,
        config,
        method["bank_hashes"],
        accepted_good_bank,
        rejected_bad_bank,
    )

    artm = import_module("artm")
    TopicModel = getattr(
        import_module("topicnet.cooking_machine.models"), "TopicModel"
    )
    runtime = method["runtime"]
    artm_model = artm.ARTM(
        topic_names=list(config.topic_ids),
        num_processors=runtime["num_processors"],
        num_document_passes=runtime["num_document_passes"],
        dictionary=inputs.dictionary,
        seed=method["seed"],
        theta_columns_naming="title",
    )
    artm_model.scores.add(
        artm.PerplexityScore(name="train_perplexity", dictionary=inputs.dictionary)
    )
    topic_model = TopicModel(artm_model, model_id="phase-a-method")

    native_by_start = _native_regularizers_by_start(
        artm, inputs.dictionary, config, method
    )
    custom = (
        _custom_regularizers(
            config, method, accepted_good_bank, rejected_bad_bank
        )
        if any(item.get("formula") in {10, 11} for item in method["regularizers"])
        else {}
    )
    batches = inputs.split_datasets["fit"].get_batch_vectorizer()
    diagnostics: list[ModelPassDiagnostic] = []
    snapshots: list[NormalizedPhiSnapshot] = []
    collection_passes = method["schedule"]["collection_passes"]
    for pass_number in range(1, collection_passes + 1):
        for regularizer in native_by_start.get(pass_number, ()):
            artm_model.regularizers.add(regularizer)
        topic_model._fit(
            batches,
            num_iterations=1,
            custom_regularizers=custom or None,
        )
        snapshot = _phi_snapshot(topic_model, inputs, config, pass_number)
        perplexity = float(
            artm_model.score_tracker["train_perplexity"].last_value
        )
        diagnostic = ModelPassDiagnostic(
            pass_number=pass_number,
            native_train_perplexity=perplexity,
            phi_sha256=snapshot.phi_sha256,
        )
        snapshots.append(snapshot)
        diagnostics.append(diagnostic)
    return TopicNetModelAdapter(
        topic_model,
        config.main_modality,
        descriptor,
        tuple(diagnostics),
        tuple(snapshots),
    )


def _native_regularizers_by_start(
    artm: object,
    dictionary: object,
    config: PhaseAModelConfig,
    method: Mapping[str, object],
) -> dict[int, tuple[object, ...]]:
    grouped: dict[int, list[object]] = {}

    def add(start: int, regularizer: object) -> None:
        grouped.setdefault(start, []).append(regularizer)

    lda_priors = method["lda_priors"]
    if lda_priors is not None:
        method_id = method["method_id"]
        topic_count = len(config.specific_topic_ids)
        if method_id == "lda-asymmetric":
            alpha = np.fromiter(
                (1.0 / (index + np.sqrt(topic_count)) for index in range(topic_count)),
                dtype=np.float64,
                count=topic_count,
            )
            alpha /= alpha.sum()
            alpha_values: float | np.ndarray = alpha
            eta = 1.0 / topic_count
        elif method_id == "lda-symmetric":
            alpha_values = 1.0 / topic_count
            eta = 1.0 / topic_count
        elif method_id == "lda-heuristic":
            alpha_values = 50.0 / topic_count
            eta = 0.01
        else:  # impossible after public descriptor validation
            raise ValueError("unsupported LDA method")
        add(
            1,
            artm.SmoothSparsePhiRegularizer(
                name="lda-phi-prior",
                tau=eta,
                class_ids=[config.main_modality],
                topic_names=list(config.specific_topic_ids),
            ),
        )
        if isinstance(alpha_values, np.ndarray):
            for index, (topic_id, tau) in enumerate(
                zip(config.specific_topic_ids, alpha_values, strict=True)
            ):
                add(
                    1,
                    artm.SmoothSparseThetaRegularizer(
                        name=f"lda-theta-prior-{index}",
                        tau=float(tau),
                        topic_names=[topic_id],
                    ),
                )
        else:
            add(
                1,
                artm.SmoothSparseThetaRegularizer(
                    name="lda-theta-prior",
                    tau=alpha_values,
                    topic_names=list(config.specific_topic_ids),
                ),
            )

    regularizers = method["regularizers"]
    relative = tuple(
        item for item in regularizers if item["name"] in {"smooth", "sparse"}
    )
    transform = None
    data_stats = None
    modality_weights = {config.main_modality: 1.0}
    if relative:
        relative_tools = import_module("topicnet.cooking_machine.rel_toolbox_lite")
        data_stats = relative_tools.count_vocab_size(dictionary, modality_weights)
        transform = relative_tools.transform_regularizer
    for ordinal, specification in enumerate(regularizers):
        name = specification["name"]
        topic_ids = (
            config.background_topic_ids
            if specification["topics"] == "background"
            else config.specific_topic_ids
        )
        start = specification["active_passes"][0]
        if name in {"smooth", "sparse"}:
            tau = specification["relative_tau"]
            for matrix in specification["matrices"]:
                if matrix == "phi":
                    raw = artm.SmoothSparsePhiRegularizer(
                        name=f"{name}-phi-{ordinal}",
                        tau=tau,
                        class_ids=[config.main_modality],
                        topic_names=list(topic_ids),
                    )
                else:
                    raw = artm.SmoothSparseThetaRegularizer(
                        name=f"{name}-theta-{ordinal}",
                        tau=tau,
                        topic_names=list(topic_ids),
                    )
                add(
                    start,
                    transform(
                        data_stats,
                        raw,
                        modality_weights,
                        n_topics=len(topic_ids),
                    ),
                )
        elif name == "decorrelate":
            add(
                start,
                artm.DecorrelatorPhiRegularizer(
                    name=f"decorrelate-phi-{ordinal}",
                    tau=specification["relative_tau"],
                    gamma=specification["gamma"],
                    class_ids=[config.main_modality],
                    topic_names=list(topic_ids),
                ),
            )
    return {start: tuple(items) for start, items in grouped.items()}


def _custom_regularizers(
    config: PhaseAModelConfig,
    method: Mapping[str, object],
    good: PhiBank | None,
    bad: PhiBank | None,
) -> dict[str, object]:
    from .topic_phi_regularizers import (
        BankMeanExternalPhiFilterRegularizer,
        ExternalPhiFilterRegularizer,
        WeightedPhiFixingRegularizer,
    )

    result: dict[str, object] = {}
    fixed = good.topic_ids if good is not None else ()
    active = tuple(
        topic_id for topic_id in config.specific_topic_ids if topic_id not in set(fixed)
    )
    for specification in method["regularizers"]:
        formula = specification.get("formula")
        if formula == 10:
            regularizer = WeightedPhiFixingRegularizer(
                "fix-accepted-good",
                float(specification["absolute_tau"]),
                good,
                fixed_topic_ids=fixed,
                specific_topic_ids=config.specific_topic_ids,
                background_topic_ids=config.background_topic_ids,
            )
            result[regularizer.name] = regularizer
        elif formula == 11:
            bank = good if specification["bank"] == "accepted_good" else bad
            regularizer_type = {
                "ITAR": ExternalPhiFilterRegularizer,
                "ITAR_BANK_MEAN": BankMeanExternalPhiFilterRegularizer,
            }[specification["variant"]]
            regularizer = regularizer_type(
                f"external-filter-{specification['bank']}",
                float(specification["absolute_tau"]),
                bank,
                fixed_topic_ids=fixed,
                active_topic_ids=active,
                specific_topic_ids=config.specific_topic_ids,
                background_topic_ids=config.background_topic_ids,
                variant=specification["variant"],
            )
            result[regularizer.name] = regularizer
    return result


def _validate_banks(
    inputs: CanonicalModelInputs,
    config: PhaseAModelConfig,
    hashes: object,
    good: PhiBank | None,
    bad: PhiBank | None,
) -> None:
    if hashes is None:
        if good is not None or bad is not None:
            raise ValueError("candidate methods cannot receive Phi banks")
        return
    provided = {"accepted_good": good, "rejected_bad": bad}
    for name, bank in provided.items():
        expected_hash = hashes[name]
        if (expected_hash is None) != (bank is None):
            raise ValueError(f"{name} bank presence differs from the method descriptor")
        if bank is None:
            continue
        if bank.canonical_sha256 != expected_hash:
            raise ValueError(f"{name} bank hash differs from the method descriptor")
        if (
            bank.dictionary_identity != inputs.dictionary_identity
            or bank.main_modality != config.main_modality
        ):
            raise ValueError(f"{name} bank identity differs from canonical inputs")
    if good is not None and (
        len(set(good.topic_ids)) != len(good.topic_ids)
        or any(topic_id not in config.specific_topic_ids for topic_id in good.topic_ids)
    ):
        raise ValueError(
            "accepted-good bank topics must be unique current specific IDs"
        )


def _phi_snapshot(
    topic_model: object,
    inputs: CanonicalModelInputs,
    config: PhaseAModelConfig,
    pass_number: int,
) -> NormalizedPhiSnapshot:
    frame = topic_model.get_phi(
        topic_names=list(config.topic_ids), class_ids=[config.main_modality]
    )
    observed = tuple((str(a), str(b)) for a, b in frame.index)
    if set(observed) != set(inputs.dictionary_identity) or len(observed) != len(
        inputs.dictionary_identity
    ):
        raise ValueError("training Phi identity differs from canonical inputs")
    if tuple(str(column) for column in frame.columns) != config.topic_ids:
        raise ValueError("training Phi topic order differs from configuration")
    values = np.asarray(
        frame.loc[list(inputs.dictionary_identity), list(config.topic_ids)],
        dtype=np.float64,
    )
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("training Phi must be finite and non-negative")
    sums = values.sum(axis=0)
    if np.any(sums <= 0):
        raise ValueError("training Phi columns must have positive mass")
    normalized = np.ascontiguousarray(values / sums, dtype="<f8")
    value_bytes = normalized.tobytes(order="C")
    return NormalizedPhiSnapshot(
        pass_number=pass_number,
        dictionary_identity=inputs.dictionary_identity,
        topic_ids=config.topic_ids,
        phi_sha256=sha256(value_bytes).hexdigest(),
        _shape=normalized.shape,
        _values_bytes=value_bytes,
    )


def _validate_vw(path: Path, expected_ids: tuple[str, ...], modality: str) -> None:
    observed: list[str] = []
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n") or b"\r" in raw:
                raise ValueError(f"canonical VW is not LF-framed: {path}")
            try:
                line = raw[:-1].decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"canonical VW is not UTF-8: {path}") from error
            if any(character.isspace() and character != " " for character in line):
                raise ValueError(f"canonical VW contains non-space whitespace: {path}")
            fields = line.split(" ")
            if (
                len(fields) < 3
                or any(not field for field in fields)
                or fields[1] != f"|{modality}"
                or "|" in fields[0]
                or any("|" in field for field in fields[2:])
            ):
                raise ValueError(f"canonical VW must contain only {modality}: {path}")
            observed.append(fields[0])
    if tuple(observed) != expected_ids:
        raise ValueError(f"canonical VW IDs differ from splits.json: {path}")


def _dictionary_identity(dictionary: Any) -> tuple[tuple[str, str], ...]:
    data = dictionary._master.get_dictionary(dictionary._name)
    return tuple(zip(data.class_id, data.token))


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid JSON: {path}") from error


def _digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
