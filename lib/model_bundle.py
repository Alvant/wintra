"""Deterministic, atomic model bundles at the external topic-model boundary."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import errno
from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import MappingProxyType
from typing import Mapping, Protocol, Sequence

import numpy as np

from .data_protocol import canonical_json_bytes
from .method_contract import ModelMethodDescriptor


BUNDLE_SCHEMA = "intracoh-phase-a-model-bundle-2"
MATRIX_SCHEMA = "intracoh-model-matrix-1"
SPLITS = ("fit", "calibration", "validation")
PHASE_A_INPUT_HASH_KEYS = (
    "dictionary-first.json",
    "dictionary.native",
    "splits.json",
    "fit.vw",
    "calibration.vw",
    "validation.vw",
)
PHASE_A_RUNTIME_PINS: Mapping[str, str] = MappingProxyType(
    {
        "bigartm10": "0.10.1",
        "numpy": "1.24.4",
        "pandas": "2.0.3",
        "protobuf": "3.20.3",
        "python": "3.11.15",
        "scipy": "1.10.1",
        "topicnet": "0.9.0",
    }
)
_FORBIDDEN_NATIVE_SUFFIXES = frozenset({".dill", ".pickle", ".pkl"})
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1


@dataclass(frozen=True, slots=True)
class PhaseAModelConfig:
    """Immutable scientific and runtime configuration for one model bundle."""

    dataset: str
    unit_type: str
    seed: int
    num_processors: int
    collection_passes: int
    num_document_passes: int
    specific_topic_ids: tuple[str, ...]
    background_topic_ids: tuple[str, ...]
    main_modality: str
    input_hashes: Mapping[str, str]
    runtime_pins: Mapping[str, str]
    method: ModelMethodDescriptor

    def __post_init__(self) -> None:
        for name in ("dataset", "unit_type"):
            _require_nonempty_string(getattr(self, name), name)
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(self.num_processors) is not int or self.num_processors != 1:
            raise ValueError("num_processors must be exactly 1")
        for name in ("collection_passes", "num_document_passes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

        _validate_topic_ids(self.specific_topic_ids, "specific_topic_ids")
        _validate_topic_ids(self.background_topic_ids, "background_topic_ids")
        if not self.specific_topic_ids:
            raise ValueError("specific_topic_ids must not be empty")
        if set(self.specific_topic_ids).intersection(self.background_topic_ids):
            raise ValueError("specific and background topic IDs must be disjoint")

        _require_nonempty_string(self.main_modality, "main_modality")
        if not self.main_modality.startswith("@") or any(
            character.isspace() for character in self.main_modality
        ):
            raise ValueError("main_modality must be one VW modality name")
        hashes = _immutable_string_mapping(self.input_hashes, "input_hashes")
        if any(
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in hashes.values()
        ):
            raise ValueError("input hashes must be lowercase SHA-256 digests")
        if set(hashes) != set(PHASE_A_INPUT_HASH_KEYS):
            raise ValueError(
                "input_hashes must contain exactly the canonical Phase-A inputs"
            )
        pins = _immutable_string_mapping(self.runtime_pins, "runtime_pins")
        if dict(pins) != dict(PHASE_A_RUNTIME_PINS):
            raise ValueError("runtime_pins must equal the exact D-126 runtime pins")
        object.__setattr__(self, "input_hashes", hashes)
        object.__setattr__(self, "runtime_pins", pins)
        if not isinstance(self.method, ModelMethodDescriptor):
            raise TypeError("method must be an immutable ModelMethodDescriptor")
        method = self.method.payload
        topology = method["topology"]
        runtime = method["runtime"]
        schedule = method["schedule"]
        if method["unit_type"] != self.unit_type:
            raise ValueError("unit_type differs from the model method descriptor")
        if method["seed"] != self.seed:
            raise ValueError("seed differs from the model method descriptor")
        if (
            topology["specific_topics"] != len(self.specific_topic_ids)  # type: ignore[index]
            or topology["background_topics"] != len(self.background_topic_ids)  # type: ignore[index]
        ):
            raise ValueError("topic counts differ from the model method descriptor")
        if runtime["num_processors"] != self.num_processors:  # type: ignore[index]
            raise ValueError("num_processors differs from the model method descriptor")
        if runtime["num_document_passes"] != self.num_document_passes:  # type: ignore[index]
            raise ValueError("num_document_passes differs from the model method descriptor")
        if schedule["collection_passes"] != self.collection_passes:  # type: ignore[index]
            raise ValueError("collection_passes differs from the model method descriptor")

    @property
    def topic_ids(self) -> tuple[str, ...]:
        """Return the authoritative matrix topic order."""

        return self.specific_topic_ids + self.background_topic_ids

    def to_dict(self) -> dict[str, object]:
        """Return the complete canonical configuration payload."""

        return {
            "background_topic_ids": list(self.background_topic_ids),
            "collection_passes": self.collection_passes,
            "dataset": self.dataset,
            "input_hashes": dict(self.input_hashes),
            "main_modality": self.main_modality,
            "method": self.method.to_dict(),
            "num_document_passes": self.num_document_passes,
            "num_processors": self.num_processors,
            "runtime_pins": dict(self.runtime_pins),
            "schema_version": BUNDLE_SCHEMA,
            "seed": self.seed,
            "specific_topic_ids": list(self.specific_topic_ids),
            "unit_type": self.unit_type,
        }


@dataclass(frozen=True, slots=True)
class ModelPassDiagnostic:
    """One immutable native training observation for a completed pass."""

    pass_number: int
    native_train_perplexity: float
    phi_sha256: str

    def __post_init__(self) -> None:
        if type(self.pass_number) is not int or self.pass_number < 1:
            raise ValueError("pass_number must be a positive integer")
        if not isinstance(self.native_train_perplexity, float) or not math.isfinite(
            self.native_train_perplexity
        ):
            raise ValueError("native_train_perplexity must be a finite float")
        if not isinstance(self.phi_sha256, str) or len(self.phi_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.phi_sha256
        ):
            raise ValueError("phi_sha256 must be a lowercase SHA-256 digest")

    def to_dict(self) -> dict[str, object]:
        return {
            "native_train_perplexity": self.native_train_perplexity,
            "pass_number": self.pass_number,
            "phi_sha256": self.phi_sha256,
        }


class PhaseAModelBoundary(Protocol):
    """Structural boundary implemented by the external runtime adapter."""

    @property
    def method(self) -> ModelMethodDescriptor: ...

    def dump_native(self, target: Path) -> None: ...

    def get_phi(
        self,
        dictionary_identity: tuple[tuple[str, str], ...],
        topic_ids: tuple[str, ...],
    ) -> object: ...

    def get_theta(
        self,
        split: str,
        dataset: object,
        topic_ids: tuple[str, ...],
        document_ids: tuple[str, ...],
    ) -> object: ...

    def get_training_diagnostics(self) -> tuple[ModelPassDiagnostic, ...]: ...


def write_phase_a_model_bundle(
    target: Path,
    config: PhaseAModelConfig,
    model: PhaseAModelBoundary,
    *,
    split_datasets: Mapping[str, object],
    dictionary_identity: Sequence[tuple[str, str]],
    split_document_ids: Mapping[str, Sequence[str]],
) -> Path:
    """Write and atomically publish one new-only model bundle.

    TopicNet/BigARTM objects remain behind ``model``; this module imports neither
    runtime and never serializes their Python wrappers.
    """

    output = Path(target)
    if not isinstance(config, PhaseAModelConfig):
        raise TypeError("config must be a PhaseAModelConfig")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"model bundle target already exists: {output}")
    trained_method = model.method
    if not isinstance(trained_method, ModelMethodDescriptor):
        raise TypeError("model method must be an immutable ModelMethodDescriptor")
    if trained_method.canonical_bytes != config.method.canonical_bytes:
        raise ValueError("trained model method differs from the publication config")
    datasets = _exact_splits(split_datasets, "split_datasets")
    document_ids = {
        split: _document_ids(values, split)
        for split, values in _exact_splits(
            split_document_ids, "split_document_ids"
        ).items()
    }
    if (
        not isinstance(dictionary_identity, Sequence)
        or isinstance(dictionary_identity, (str, bytes))
        or not dictionary_identity
    ):
        raise ValueError("dictionary_identity must be a non-empty sequence")
    identity: list[tuple[str, str]] = []
    for item in dictionary_identity:
        if (
            not isinstance(item, Sequence)
            or isinstance(item, (str, bytes))
            or len(item) != 2
        ):
            raise ValueError("dictionary identity rows must be class/token pairs")
        class_id, token = item
        _require_nonempty_string(class_id, "dictionary class_id")
        _require_nonempty_string(token, "dictionary token")
        if class_id != config.main_modality:
            raise ValueError("dictionary identity must contain only the main modality")
        identity.append((class_id, token))
    if len(set(identity)) != len(identity):
        raise ValueError("dictionary identity rows must be unique")
    frozen_identity = tuple(identity)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    )
    try:
        _write_json(staging / "config.json", config.to_dict())
        native = staging / "model"
        native.mkdir()
        model.dump_native(native)
        if set(staging.iterdir()) != {staging / "config.json", native}:
            raise ValueError("native dump wrote outside the model directory")
        native_entries = list(native.rglob("*"))
        native_files = [path for path in native_entries if path.is_file()]
        if not native_files:
            raise ValueError("native model checkpoint must contain at least one file")
        if any(
            path.is_symlink() or not (path.is_file() or path.is_dir())
            for path in native_entries
        ):
            raise ValueError("native model checkpoint contains a non-file entry")
        if any(
            _FORBIDDEN_NATIVE_SUFFIXES.intersection(
                suffix.lower() for suffix in path.suffixes
            )
            for path in native_files
        ):
            raise ValueError("TopicNet pickle/dill artifacts are forbidden")

        phi = _write_matrix(
            staging / "phi",
            model.get_phi(frozen_identity, config.topic_ids),
            row_labels=frozen_identity,
            column_labels=config.topic_ids,
        )
        training_diagnostics = model.get_training_diagnostics()
        if (
            not isinstance(training_diagnostics, tuple)
            or len(training_diagnostics) != config.collection_passes
            or any(
                not isinstance(item, ModelPassDiagnostic)
                for item in training_diagnostics
            )
            or tuple(item.pass_number for item in training_diagnostics)
            != tuple(range(1, config.collection_passes + 1))
        ):
            raise ValueError("training diagnostics must cover each collection pass exactly")
        if training_diagnostics[-1].phi_sha256 != _normalized_phi_sha256(phi):
            raise ValueError("final training diagnostic Phi hash differs from final Phi")
        theta_diagnostics: dict[str, object] = {}
        for split in SPLITS:
            matrix = _write_matrix(
                staging / f"theta-{split}",
                model.get_theta(
                    split,
                    datasets[split],
                    config.topic_ids,
                    document_ids[split],
                ),
                row_labels=config.topic_ids,
                column_labels=document_ids[split],
            )
            theta_diagnostics[split] = _matrix_diagnostics(matrix)

        _write_json(
            staging / "diagnostics.json",
            {
                "completed_collection_passes": config.collection_passes,
                "matrices": {
                    "phi": _matrix_diagnostics(phi),
                    "theta": theta_diagnostics,
                },
                "schema_version": BUNDLE_SCHEMA,
                "training_passes": [
                    diagnostic.to_dict() for diagnostic in training_diagnostics
                ],
            },
        )
        manifest_path = staging / "checksum-manifest.json"
        manifest_entries = []
        for path in sorted(
            candidate for candidate in staging.rglob("*") if candidate.is_file()
        ):
            relative = path.relative_to(staging).as_posix()
            if relative in {manifest_path.name, "SUCCESS"}:
                continue
            manifest_entries.append(
                {
                    "path": relative,
                    "sha256": _file_sha256(path),
                    "size_bytes": path.stat().st_size,
                }
            )
        _write_json(
            manifest_path,
            {
                "files": manifest_entries,
                "schema_version": BUNDLE_SCHEMA,
            },
        )
        _write_json(
            staging / "SUCCESS",
            {
                "checksum_manifest_sha256": _file_sha256(manifest_path),
                "schema_version": BUNDLE_SCHEMA,
                "status": "SUCCESS",
            },
        )
        _rename_new_only(staging, output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return output


def _write_matrix(
    stem: Path,
    values: object,
    *,
    row_labels: Sequence[object],
    column_labels: Sequence[str],
) -> np.ndarray:
    source = np.asarray(values)
    if source.ndim != 2 or source.dtype.kind not in "iuf":
        raise ValueError("model matrix must be a two-dimensional real numeric array")
    expected_shape = (len(row_labels), len(column_labels))
    if source.shape != expected_shape:
        raise ValueError(
            f"model matrix shape mismatch: expected {expected_shape}, got {source.shape}"
        )
    matrix = np.ascontiguousarray(source, dtype=np.dtype("<f8"))
    if not np.isfinite(matrix).all():
        raise ValueError("model matrix values must all be finite")
    data = matrix.tobytes(order="C")
    data_path = stem.with_suffix(".f64le")
    data_path.write_bytes(data)
    _write_json(
        stem.with_suffix(".json"),
        {
            "column_labels": list(column_labels),
            "data_sha256": sha256(data).hexdigest(),
            "dtype": "<f8",
            "row_labels": [
                list(label) if isinstance(label, tuple) else label
                for label in row_labels
            ],
            "schema_version": MATRIX_SCHEMA,
            "shape": list(matrix.shape),
        },
    )
    return matrix


def _matrix_diagnostics(matrix: np.ndarray) -> dict[str, object]:
    return {
        "finite": True,
        "shape": list(matrix.shape),
        "values": int(matrix.size),
    }


def _normalized_phi_sha256(matrix: np.ndarray) -> str:
    if np.any(matrix < 0):
        raise ValueError("Phi must be non-negative")
    column_sums = matrix.sum(axis=0)
    if not np.isfinite(column_sums).all() or np.any(column_sums <= 0):
        raise ValueError("Phi columns must have positive finite mass")
    normalized = np.ascontiguousarray(matrix / column_sums, dtype="<f8")
    return sha256(normalized.tobytes(order="C")).hexdigest()


def _exact_splits(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != set(SPLITS):
        raise ValueError(f"{name} must contain exactly {SPLITS!r}")
    return {split: value[split] for split in SPLITS}


def _document_ids(value: object, split: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{split} document IDs must be a non-empty sequence")
    identifiers = tuple(value)
    for identifier in identifiers:
        _require_nonempty_string(identifier, f"{split} document ID")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{split} document IDs must be unique")
    return identifiers


def _validate_topic_ids(value: object, name: str) -> None:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be an immutable tuple")
    for topic_id in value:
        _require_nonempty_string(topic_id, name)
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must contain unique topic IDs")


def _immutable_string_mapping(value: object, name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} names must be strings")
    copied: dict[str, str] = {}
    for key in sorted(value):
        _require_nonempty_string(key, f"{name} name")
        _require_nonempty_string(value[key], f"{name}[{key!r}]")
        copied[key] = value[key]
    return MappingProxyType(copied)


def _require_nonempty_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _rename_new_only(source: Path, target: Path) -> None:
    """Atomically rename a directory without replacing a concurrent target."""

    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, "atomic new-only rename is unavailable")
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        _AT_FDCWD, os.fsencode(source), _AT_FDCWD, os.fsencode(target), _RENAME_NOREPLACE
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST:
            raise FileExistsError(error_number, os.strerror(error_number), target)
        raise OSError(error_number, os.strerror(error_number), target)
