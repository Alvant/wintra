"""Strict immutable model-method contract for protocol 0.5.9."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from .data_protocol import canonical_json_bytes


DEFAULT_METHOD_SPEC_PATH = (
    Path(__file__).resolve().parents[1]
    / "specs"
    / "intracoh-0.5.9-methods.json"
)
METHOD_SCHEMA = "intracoh-method-contract-1"
MODEL_METHOD_SCHEMA = "intracoh-model-method-1"
METHOD_STATUS = "IN_PROGRESS DESIGN CHECKPOINT / NO EXECUTION AUTHORITY"
PROTOCOL_VERSION = "0.5.9-executable-freeze-preparation-checkpoint"
D151_PILOT_METHOD_SCHEMA = "intracoh-d151-label-itar-pilot-model-method-1"
D151_PILOT_PROTOCOL_VERSION = "0.6.0-d151-label-itar-normalization-pilot"
D151_BASE_METHOD_CONTRACT_SHA256 = (
    "2894087d2b748d9d7a1a6e0f4ba00c371c4cf9f1e57f778dd7bb2892213d775e"
)
_D151_PILOT_METHOD_CONTRACT = {
    "authority": False,
    "base_method_contract_sha256": D151_BASE_METHOD_CONTRACT_SHA256,
    "external_filters": [
        {"formula": 11, "normalization": "sum", "variant": "ITAR"},
        {
            "formula": 11,
            "normalization": "arithmetic-mean-per-bank",
            "variant": "ITAR_BANK_MEAN",
        },
    ],
    "protocol_version": D151_PILOT_PROTOCOL_VERSION,
    "schema_version": "intracoh-d151-label-itar-pilot-method-contract-1",
    "status": "PILOT ONLY / NO PHASE B AUTHORITY",
    "unit_type": "EXTERNAL_TUNE_FIT",
}
D151_PILOT_METHOD_CONTRACT_SHA256 = sha256(
    canonical_json_bytes(_D151_PILOT_METHOD_CONTRACT)
).hexdigest()
D151_EXTERNAL_VARIANTS = ("ITAR", "ITAR_BANK_MEAN")
FINAL_REFERENCE_FIT_METHOD_SCHEMA = (
    "intracoh-final-label-itar-reference-fit-model-method-1"
)
FINAL_REFERENCE_FIT_PROTOCOL_VERSION = "0.6.0-final-label-itar-reference-fit"
FINAL_REFERENCE_FIT_EXTERNAL_VARIANT = "ITAR_BANK_MEAN"
_FINAL_REFERENCE_FIT_METHOD_CONTRACT = {
    "authority": False,
    "base_method_contract_sha256": D151_BASE_METHOD_CONTRACT_SHA256,
    "external_filter": {
        "formula": 11,
        "normalization": "arithmetic-mean-per-bank",
        "variant": FINAL_REFERENCE_FIT_EXTERNAL_VARIANT,
    },
    "protocol_version": FINAL_REFERENCE_FIT_PROTOCOL_VERSION,
    "schema_version": "intracoh-final-label-itar-reference-fit-method-contract-1",
    "status": "FINAL REFERENCE FIT METHOD",
    "unit_type": "REFERENCE_FIT",
}
FINAL_REFERENCE_FIT_METHOD_CONTRACT_SHA256 = sha256(
    canonical_json_bytes(_FINAL_REFERENCE_FIT_METHOD_CONTRACT)
).hexdigest()
CANDIDATE_IDS = (
    "plsa",
    "lda-asymmetric",
    "lda-symmetric",
    "lda-heuristic",
    "sparse-artm-background",
    "decorrelated-plsa",
    "combined-artm-v1",
    "combined-artm-v2",
)
LABEL_ITAR_UNIT_TYPES = (
    "PROBE_FIT",
    "FIXING_TUNE_FIT",
    "EXTERNAL_BASELINE_FIT",
    "EXTERNAL_TUNE_FIT",
    "REFERENCE_FIT",
)
SEEDS = (0, 1, 2)
FIXING_WEIGHTS = tuple(10**power for power in range(8, 14))
EXTERNAL_WEIGHTS = tuple(10**power for power in range(1, 11))


@dataclass(frozen=True, slots=True)
class MethodContract:
    """A validated, recursively immutable, embeddable method descriptor."""

    descriptor: Mapping[str, object]

    def __post_init__(self) -> None:
        validate_method_descriptor(self.descriptor)
        object.__setattr__(self, "descriptor", _freeze(self.descriptor))

    def to_dict(self) -> dict[str, object]:
        """Return a detached JSON-compatible descriptor for bundle serialization."""

        return _thaw(self.descriptor)

    @property
    def canonical_bytes(self) -> bytes:
        """Return the canonical JSON bytes used when embedding the descriptor."""

        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True, init=False)
class ModelMethodDescriptor:
    """One recursively immutable method payload ready for ``config.json``."""

    payload: Mapping[str, object]

    def __init__(
        self, contract: MethodContract, payload: Mapping[str, object]
    ) -> None:
        if not isinstance(contract, MethodContract):
            raise TypeError("contract must be a MethodContract")
        validated = _validated_model_method_payload(contract, payload)
        object.__setattr__(self, "payload", _freeze(validated))

    def to_dict(self) -> dict[str, object]:
        """Return a detached JSON-compatible bundle payload."""

        return _thaw(self.payload)

    @property
    def canonical_bytes(self) -> bytes:
        """Return the canonical serialized payload."""

        return canonical_json_bytes(self.to_dict())


@dataclass(frozen=True, slots=True, init=False)
class D151PilotModelMethodDescriptor(ModelMethodDescriptor):
    """One explicitly paired D-151 normalization-pilot method payload."""

    def __init__(
        self, contract: MethodContract, payload: Mapping[str, object]
    ) -> None:
        if not isinstance(contract, MethodContract):
            raise TypeError("contract must be a MethodContract")
        validated = _validated_d151_pilot_payload(contract, payload)
        object.__setattr__(self, "payload", _freeze(validated))


@dataclass(frozen=True, slots=True, init=False)
class D198ExternalModelMethodDescriptor(ModelMethodDescriptor):
    """Exact D198 bank-mean paired baseline or tuning descriptor."""

    def __init__(self, contract: MethodContract, payload: Mapping[str, object]) -> None:
        validated = _validated_d151_pilot_payload(contract, payload, d198=True)
        object.__setattr__(self, "payload", _freeze(validated))


@dataclass(frozen=True, slots=True, init=False)
class FinalReferenceFitModelMethodDescriptor(ModelMethodDescriptor):
    """One exact final bank-mean Label-ITAR reference-fit payload."""

    def __init__(
        self, contract: MethodContract, payload: Mapping[str, object]
    ) -> None:
        if not isinstance(contract, MethodContract):
            raise TypeError("contract must be a MethodContract")
        validated = _validated_final_reference_fit_payload(contract, payload)
        object.__setattr__(self, "payload", _freeze(validated))


def load_method_contract(path: str | Path = DEFAULT_METHOD_SPEC_PATH) -> MethodContract:
    """Load the canonical non-authoritative methods declaration."""

    raw = Path(path).read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("method contract must be UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ValueError("method contract must be a JSON object")
    contract = MethodContract(value)
    if raw != contract.canonical_bytes + b"\n":
        raise ValueError("method contract is not canonical JSON with LF framing")
    return contract


def _build_model_method_payload(
    contract: MethodContract,
    *,
    unit_type: str,
    method_id: str,
    seed: int,
    specific_topics: int,
    background_topics: int,
    fixing_weight: int | None = None,
    external_weight: int | None = None,
    bank_hashes: Mapping[str, str | None] | None = None,
) -> dict[str, object]:
    """Build one exact candidate or Label-ITAR model payload.

    Selected weights and bank identities are inputs from upstream artifacts; this
    function only checks that they are admissible and records them.
    """

    if not isinstance(contract, MethodContract):
        raise TypeError("contract must be a MethodContract")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    topology = {
        "background_topics": background_topics,
        "specific_topics": specific_topics,
    }
    if unit_type == "CANDIDATE_TRAIN":
        if method_id not in CANDIDATE_IDS:
            raise ValueError("unknown candidate method ID")
        if seed not in SEEDS:
            raise ValueError("candidate seed differs from D-115")
        if fixing_weight is not None or external_weight is not None or bank_hashes is not None:
            raise ValueError("candidate methods cannot carry Label-ITAR parameters")
        configurations = contract.descriptor["candidate"]["configurations"]  # type: ignore[index]
        configuration = next(item for item in configurations if item["id"] == method_id)
        common = contract.descriptor["candidate"]["common"]  # type: ignore[index]
        if not _matches_exact(topology, configuration["topology"]):
            raise ValueError("candidate topic topology differs from its configuration")
        payload_topology = {
            **topology,
            "specific_topics_source": "method-contract.candidate.common",
        }
        payload = {
            "authority": False,
            "bank_hashes": None,
            "external_weight": None,
            "fixing_weight": None,
            "lda_priors": _thaw(configuration["lda_priors"]),
            "method_id": method_id,
            "protocol_version": PROTOCOL_VERSION,
            "regularizers": _thaw(configuration["regularizers"]),
            "runtime": {
                "num_document_passes": common["num_document_passes"],
                "num_processors": common["num_processors"],
            },
            "schedule": {
                "collection_passes": common["collection_passes"],
                **_thaw(configuration["schedule"]),
            },
            "schema_version": MODEL_METHOD_SCHEMA,
            "seed": seed,
            "topology": payload_topology,
            "unit_type": unit_type,
        }
        return payload

    if unit_type not in LABEL_ITAR_UNIT_TYPES:
        raise ValueError("unknown model unit type")
    if method_id != "label-itar":
        raise ValueError("Label-ITAR units require the label-itar method ID")
    if (
        type(specific_topics) is not int
        or specific_topics < 20
        or specific_topics % 2
        or type(background_topics) is not int
        or background_topics != 1
    ):
        raise ValueError("Label-ITAR topology must be foundation K_ref plus one background")
    units = contract.descriptor["label_itar"]["units"]  # type: ignore[index]
    common = contract.descriptor["label_itar"]["common"]  # type: ignore[index]
    unit = units[unit_type]
    allowed_seeds = unit.get("seeds", unit.get("round_seeds"))
    if seed not in allowed_seeds:
        raise ValueError(f"{unit_type} seed differs from its exact schedule")
    hashes = _bank_hashes(bank_hashes)
    _validate_label_itar_inputs(
        unit_type,
        fixing_weight=fixing_weight,
        external_weight=external_weight,
        bank_hashes=hashes,
    )
    collection_passes = unit.get(
        "collection_passes", unit.get("collection_passes_per_round")
    )
    schedule = {"collection_passes": collection_passes, "reinitialize": False}
    if unit_type == "REFERENCE_FIT":
        schedule.update(
            {
                "fresh_model": True,
                "round_index": seed,
                "round_seed": seed,
                "unit_rounds": unit["rounds"],
            }
        )
    payload_topology = {
        **topology,
        "specific_topics_source": "phase-a-foundation.k_ref",
    }
    payload = {
        "authority": False,
        "bank_hashes": hashes,
        "external_weight": external_weight,
        "fixing_weight": fixing_weight,
        "lda_priors": None,
        "method_id": method_id,
        "protocol_version": PROTOCOL_VERSION,
        "regularizers": _label_itar_regularizers(
            contract.descriptor["label_itar"]["base_regularizers"],  # type: ignore[index]
            collection_passes,
            fixing_weight=fixing_weight,
            external_weight=external_weight,
            bank_hashes=hashes,
        ),
        "runtime": _thaw(common),
        "schedule": schedule,
        "schema_version": MODEL_METHOD_SCHEMA,
        "seed": seed,
        "topology": payload_topology,
        "unit_type": unit_type,
    }
    return payload


def build_model_method_descriptor(
    contract: MethodContract,
    *,
    unit_type: str,
    method_id: str,
    seed: int,
    specific_topics: int,
    background_topics: int,
    fixing_weight: int | None = None,
    external_weight: int | None = None,
    bank_hashes: Mapping[str, str | None] | None = None,
) -> ModelMethodDescriptor:
    """Expand one exact candidate or Label-ITAR model method."""

    payload = _build_model_method_payload(
        contract,
        unit_type=unit_type,
        method_id=method_id,
        seed=seed,
        specific_topics=specific_topics,
        background_topics=background_topics,
        fixing_weight=fixing_weight,
        external_weight=external_weight,
        bank_hashes=bank_hashes,
    )
    return ModelMethodDescriptor(contract, payload)


def validate_model_method_descriptor(
    contract: MethodContract, value: Mapping[str, object]
) -> ModelMethodDescriptor:
    """Validate and freeze a serialized per-model method descriptor."""

    return ModelMethodDescriptor(contract, value)


def build_d151_pilot_model_method_descriptor(
    contract: MethodContract,
    *,
    unit_type: str,
    method_id: str,
    seed: int,
    specific_topics: int,
    background_topics: int,
    fixing_weight: int,
    external_weight: int,
    bank_hashes: Mapping[str, str | None],
    external_variant: str,
) -> D151PilotModelMethodDescriptor:
    """Build one arm of the explicitly paired D-151 pilot."""

    payload = _build_d151_pilot_payload(
        contract,
        unit_type=unit_type,
        method_id=method_id,
        seed=seed,
        specific_topics=specific_topics,
        background_topics=background_topics,
        fixing_weight=fixing_weight,
        external_weight=external_weight,
        bank_hashes=bank_hashes,
        external_variant=external_variant,
    )
    return D151PilotModelMethodDescriptor(contract, payload)


def validate_d151_pilot_model_method_descriptor(
    contract: MethodContract, value: Mapping[str, object]
) -> D151PilotModelMethodDescriptor:
    """Validate and freeze one serialized D-151 pilot descriptor."""

    return D151PilotModelMethodDescriptor(contract, value)


def build_d198_external_model_method_descriptor(contract: MethodContract, **parameters) -> D198ExternalModelMethodDescriptor:
    """Reuse D151 bank-mean math with the exact D198 paired weight-zero arm."""
    return D198ExternalModelMethodDescriptor(contract, _build_d151_pilot_payload(contract, **parameters, d198=True))


def validate_d198_external_model_method_descriptor(contract: MethodContract, value: Mapping[str, object]) -> D198ExternalModelMethodDescriptor:
    """Validate D198 external arms without changing historical D151 acceptance."""
    return D198ExternalModelMethodDescriptor(contract, value)


def build_final_reference_fit_model_method_descriptor(
    contract: MethodContract,
    *,
    unit_type: str,
    method_id: str,
    seed: int,
    specific_topics: int,
    background_topics: int,
    fixing_weight: int,
    external_weight: int,
    bank_hashes: Mapping[str, str | None],
) -> FinalReferenceFitModelMethodDescriptor:
    """Build one final bank-mean Label-ITAR reference-fit method."""

    payload = _build_final_reference_fit_payload(
        contract,
        unit_type=unit_type,
        method_id=method_id,
        seed=seed,
        specific_topics=specific_topics,
        background_topics=background_topics,
        fixing_weight=fixing_weight,
        external_weight=external_weight,
        bank_hashes=bank_hashes,
    )
    return FinalReferenceFitModelMethodDescriptor(contract, payload)


def validate_final_reference_fit_model_method_descriptor(
    contract: MethodContract, value: Mapping[str, object]
) -> FinalReferenceFitModelMethodDescriptor:
    """Validate and freeze one serialized final reference-fit descriptor."""

    return FinalReferenceFitModelMethodDescriptor(contract, value)


def _validated_model_method_payload(
    contract: MethodContract, value: Mapping[str, object]
) -> dict[str, object]:
    """Return the exact contract-derived payload after serialized validation."""

    required = {
        "authority",
        "bank_hashes",
        "external_weight",
        "fixing_weight",
        "lda_priors",
        "method_id",
        "protocol_version",
        "regularizers",
        "runtime",
        "schedule",
        "schema_version",
        "seed",
        "topology",
        "unit_type",
    }
    descriptor = _object(value, required, "model method descriptor")
    if descriptor["schema_version"] != MODEL_METHOD_SCHEMA:
        raise ValueError("unsupported model-method schema")
    topology = _object(
        descriptor["topology"],
        {"background_topics", "specific_topics", "specific_topics_source"},
        "topology",
    )
    bank_hashes = descriptor["bank_hashes"]
    if bank_hashes is not None and not isinstance(bank_hashes, Mapping):
        raise ValueError("bank_hashes must be an object or null")
    expected = _build_model_method_payload(
        contract,
        unit_type=descriptor["unit_type"],  # type: ignore[arg-type]
        method_id=descriptor["method_id"],  # type: ignore[arg-type]
        seed=descriptor["seed"],  # type: ignore[arg-type]
        specific_topics=topology["specific_topics"],  # type: ignore[arg-type]
        background_topics=topology["background_topics"],  # type: ignore[arg-type]
        fixing_weight=descriptor["fixing_weight"],  # type: ignore[arg-type]
        external_weight=descriptor["external_weight"],  # type: ignore[arg-type]
        bank_hashes=bank_hashes,  # type: ignore[arg-type]
    )
    if not _matches_exact(descriptor, expected):
        raise ValueError("model method descriptor differs from its exact method contract")
    return expected


def _build_d151_pilot_payload(
    contract: MethodContract,
    *,
    unit_type: str,
    method_id: str,
    seed: int,
    specific_topics: int,
    background_topics: int,
    fixing_weight: int,
    external_weight: int,
    bank_hashes: Mapping[str, str | None],
    external_variant: str,
    d198: bool = False,
) -> dict[str, object]:
    if not isinstance(contract, MethodContract):
        raise TypeError("contract must be a MethodContract")
    if (
        sha256(contract.canonical_bytes).hexdigest()
        != D151_BASE_METHOD_CONTRACT_SHA256
    ):
        raise ValueError("D-151 base method contract identity differs")
    if unit_type not in ({"EXTERNAL_TUNE_FIT", "EXTERNAL_BASELINE_FIT"} if d198 else {"EXTERNAL_TUNE_FIT"}) or method_id != "label-itar":
        raise ValueError("D-151 pilot methods require EXTERNAL_TUNE_FIT label-itar")
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("D-151 pilot seed differs from its exact schedule")
    if (
        type(specific_topics) is not int
        or specific_topics < 20
        or specific_topics % 2
        or type(background_topics) is not int
        or background_topics != 1
    ):
        raise ValueError("D-151 pilot topology must be K_ref plus one background")
    if type(fixing_weight) is not int or fixing_weight not in FIXING_WEIGHTS:
        raise ValueError("fixing weight is outside the exact D-115 grid")
    if type(external_weight) is not int or (external_weight != 0 if d198 and unit_type == "EXTERNAL_BASELINE_FIT" else external_weight <= 0):
        raise ValueError("D-151 pilot external weight must be a positive integer")
    if external_variant not in D151_EXTERNAL_VARIANTS:
        raise ValueError("unknown D-151 pilot external variant")
    if d198 and (external_variant != "ITAR_BANK_MEAN" or (unit_type == "EXTERNAL_TUNE_FIT" and external_weight not in EXTERNAL_WEIGHTS)):
        raise ValueError("D198 requires the frozen ITAR_BANK_MEAN external grid")
    hashes = _bank_hashes(bank_hashes)
    if hashes["accepted_good"] is None:
        raise ValueError("D-151 pilot methods require an accepted-good bank")

    collection_passes = contract.descriptor["label_itar"]["units"][unit_type][  # type: ignore[index]
        "collection_passes"
    ]
    topology = {
        "background_topics": background_topics,
        "specific_topics": specific_topics,
        "specific_topics_source": "phase-a-foundation.k_ref",
    }
    regularizers = _label_itar_regularizers(
        contract.descriptor["label_itar"]["base_regularizers"],  # type: ignore[index]
        collection_passes,
        fixing_weight=fixing_weight,
        external_weight=external_weight,
        bank_hashes=hashes,
    )
    for regularizer in regularizers:
        if regularizer.get("formula") == 11:
            regularizer["variant"] = external_variant
    return {
        "authority": False,
        "bank_hashes": hashes,
        "external_variant": external_variant,
        "external_weight": external_weight,
        "fixing_weight": fixing_weight,
        "lda_priors": None,
        "method_contract_sha256": D151_PILOT_METHOD_CONTRACT_SHA256,
        "method_id": method_id,
        "protocol_version": D151_PILOT_PROTOCOL_VERSION,
        "regularizers": regularizers,
        "runtime": _thaw(contract.descriptor["label_itar"]["common"]),  # type: ignore[index]
        "schedule": {
            "collection_passes": collection_passes,
            "reinitialize": False,
        },
        "schema_version": D151_PILOT_METHOD_SCHEMA,
        "seed": seed,
        "topology": topology,
        "unit_type": unit_type,
    }


def _validated_d151_pilot_payload(
    contract: MethodContract, value: Mapping[str, object], *, d198: bool = False
) -> dict[str, object]:
    required = {
        "authority",
        "bank_hashes",
        "external_variant",
        "external_weight",
        "fixing_weight",
        "lda_priors",
        "method_contract_sha256",
        "method_id",
        "protocol_version",
        "regularizers",
        "runtime",
        "schedule",
        "schema_version",
        "seed",
        "topology",
        "unit_type",
    }
    descriptor = _object(value, required, "D-151 pilot method descriptor")
    if descriptor["schema_version"] != D151_PILOT_METHOD_SCHEMA:
        raise ValueError("unsupported D-151 pilot model-method schema")
    topology = _object(
        descriptor["topology"],
        {"background_topics", "specific_topics", "specific_topics_source"},
        "topology",
    )
    bank_hashes = descriptor["bank_hashes"]
    if not isinstance(bank_hashes, Mapping):
        raise ValueError("bank_hashes must be an object")
    expected = _build_d151_pilot_payload(
        contract,
        unit_type=descriptor["unit_type"],  # type: ignore[arg-type]
        method_id=descriptor["method_id"],  # type: ignore[arg-type]
        seed=descriptor["seed"],  # type: ignore[arg-type]
        specific_topics=topology["specific_topics"],  # type: ignore[arg-type]
        background_topics=topology["background_topics"],  # type: ignore[arg-type]
        fixing_weight=descriptor["fixing_weight"],  # type: ignore[arg-type]
        external_weight=descriptor["external_weight"],  # type: ignore[arg-type]
        bank_hashes=bank_hashes,  # type: ignore[arg-type]
        external_variant=descriptor["external_variant"],  # type: ignore[arg-type]
        d198=d198,
    )
    if not _matches_exact(descriptor, expected):
        raise ValueError("D-151 pilot descriptor differs from its exact contract")
    return expected


def _build_final_reference_fit_payload(
    contract: MethodContract,
    *,
    unit_type: str,
    method_id: str,
    seed: int,
    specific_topics: int,
    background_topics: int,
    fixing_weight: int,
    external_weight: int,
    bank_hashes: Mapping[str, str | None],
) -> dict[str, object]:
    if not isinstance(contract, MethodContract):
        raise TypeError("contract must be a MethodContract")
    if sha256(contract.canonical_bytes).hexdigest() != D151_BASE_METHOD_CONTRACT_SHA256:
        raise ValueError("final reference-fit base method contract identity differs")
    if unit_type != "REFERENCE_FIT" or method_id != "label-itar":
        raise ValueError("final reference methods require REFERENCE_FIT label-itar")
    if type(seed) is not int or seed not in range(20):
        raise ValueError("final reference-fit seed differs from its exact schedule")
    if (
        type(specific_topics) is not int
        or specific_topics < 20
        or specific_topics % 2
        or type(background_topics) is not int
        or background_topics != 1
    ):
        raise ValueError("final reference-fit topology must be K_ref plus one background")
    if type(fixing_weight) is not int or fixing_weight not in FIXING_WEIGHTS:
        raise ValueError("fixing weight is outside the exact D-115 grid")
    if type(external_weight) is not int or external_weight <= 0:
        raise ValueError("final reference-fit external weight must be a positive integer")
    hashes = _bank_hashes(bank_hashes)
    unit = contract.descriptor["label_itar"]["units"][unit_type]  # type: ignore[index]
    collection_passes = unit["collection_passes_per_round"]
    regularizers = _label_itar_regularizers(
        contract.descriptor["label_itar"]["base_regularizers"],  # type: ignore[index]
        collection_passes,
        fixing_weight=fixing_weight,
        external_weight=external_weight,
        bank_hashes=hashes,
    )
    for regularizer in regularizers:
        if regularizer.get("formula") == 11:
            regularizer["variant"] = FINAL_REFERENCE_FIT_EXTERNAL_VARIANT
    return {
        "authority": False,
        "bank_hashes": hashes,
        "external_variant": FINAL_REFERENCE_FIT_EXTERNAL_VARIANT,
        "external_weight": external_weight,
        "fixing_weight": fixing_weight,
        "lda_priors": None,
        "method_contract_sha256": FINAL_REFERENCE_FIT_METHOD_CONTRACT_SHA256,
        "method_id": method_id,
        "protocol_version": FINAL_REFERENCE_FIT_PROTOCOL_VERSION,
        "regularizers": regularizers,
        "runtime": _thaw(contract.descriptor["label_itar"]["common"]),  # type: ignore[index]
        "schedule": {
            "collection_passes": collection_passes,
            "fresh_model": True,
            "reinitialize": False,
            "round_index": seed,
            "round_seed": seed,
            "unit_rounds": unit["rounds"],
        },
        "schema_version": FINAL_REFERENCE_FIT_METHOD_SCHEMA,
        "seed": seed,
        "topology": {
            "background_topics": background_topics,
            "specific_topics": specific_topics,
            "specific_topics_source": "phase-a-foundation.k_ref",
        },
        "unit_type": unit_type,
    }


def _validated_final_reference_fit_payload(
    contract: MethodContract, value: Mapping[str, object]
) -> dict[str, object]:
    required = {
        "authority",
        "bank_hashes",
        "external_variant",
        "external_weight",
        "fixing_weight",
        "lda_priors",
        "method_contract_sha256",
        "method_id",
        "protocol_version",
        "regularizers",
        "runtime",
        "schedule",
        "schema_version",
        "seed",
        "topology",
        "unit_type",
    }
    descriptor = _object(value, required, "final reference-fit method descriptor")
    if descriptor["schema_version"] != FINAL_REFERENCE_FIT_METHOD_SCHEMA:
        raise ValueError("unsupported final reference-fit model-method schema")
    topology = _object(
        descriptor["topology"],
        {"background_topics", "specific_topics", "specific_topics_source"},
        "topology",
    )
    bank_hashes = descriptor["bank_hashes"]
    if not isinstance(bank_hashes, Mapping):
        raise ValueError("bank_hashes must be an object")
    expected = _build_final_reference_fit_payload(
        contract,
        unit_type=descriptor["unit_type"],  # type: ignore[arg-type]
        method_id=descriptor["method_id"],  # type: ignore[arg-type]
        seed=descriptor["seed"],  # type: ignore[arg-type]
        specific_topics=topology["specific_topics"],  # type: ignore[arg-type]
        background_topics=topology["background_topics"],  # type: ignore[arg-type]
        fixing_weight=descriptor["fixing_weight"],  # type: ignore[arg-type]
        external_weight=descriptor["external_weight"],  # type: ignore[arg-type]
        bank_hashes=bank_hashes,  # type: ignore[arg-type]
    )
    if not _matches_exact(descriptor, expected):
        raise ValueError("final reference-fit descriptor differs from its exact contract")
    return expected


def validate_method_descriptor(value: Mapping[str, object]) -> None:
    """Reject any schema, roster, topology, or schedule drift from D-115."""

    root = _object(
        value,
        {"authority", "candidate", "label_itar", "protocol_version", "schema_version", "status"},
        "method contract",
    )
    if root["schema_version"] != METHOD_SCHEMA:
        raise ValueError("unsupported method-contract schema")
    if root["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("unexpected protocol version")
    if root["authority"] is not False or root["status"] != METHOD_STATUS:
        raise ValueError("method contract must remain non-authoritative")
    _validate_candidates(root["candidate"])
    _validate_label_itar(root["label_itar"])


def _validate_candidates(value: object) -> None:
    candidate = _object(value, {"common", "configurations"}, "candidate")
    common = _object(
        candidate["common"],
        {
            "collection_passes",
            "num_document_passes",
            "num_processors",
            "seeds",
            "specific_topics",
        },
        "candidate.common",
    )
    if not _matches_exact(common, {
        "collection_passes": 20,
        "num_document_passes": 10,
        "num_processors": 1,
        "seeds": list(SEEDS),
        "specific_topics": 20,
    }):
        raise ValueError("candidate common controls differ from D-115")

    configurations = _array(candidate["configurations"], "candidate.configurations")
    expected = _candidate_configurations()
    identifiers = tuple(
        configuration.get("id") if isinstance(configuration, Mapping) else None
        for configuration in configurations
    )
    if identifiers != CANDIDATE_IDS:
        raise ValueError("candidate configuration roster differs from D-115")
    for actual, required in zip(configurations, expected, strict=True):
        configuration_id = required["id"]
        actual_mapping = _object(
            actual,
            {"id", "lda_priors", "regularizers", "schedule", "topology"},
            f"candidate {configuration_id}",
        )
        if not _matches_exact(actual_mapping, required):
            raise ValueError(f"candidate {configuration_id} method differs from D-115")


def _validate_label_itar(value: object) -> None:
    label_itar = _object(
        value,
        {"base_regularizers", "common", "core_external", "method_id", "topology", "units"},
        "label_itar",
    )
    common = _object(
        label_itar["common"], {"num_document_passes", "num_processors"}, "label_itar.common"
    )
    if not _matches_exact(common, {"num_document_passes": 10, "num_processors": 1}):
        raise ValueError("Label-ITAR common controls differ from D-115")
    if not _matches_exact(label_itar["base_regularizers"], [
        {
            "matrices": ["phi", "theta"],
            "name": "smooth",
            "relative_tau": 0.05,
            "topics": "background",
        },
        {
            "matrices": ["phi", "theta"],
            "name": "sparse",
            "relative_tau": -0.05,
            "topics": "specific",
        },
        {
            "gamma": 0,
            "matrices": ["phi"],
            "name": "decorrelate",
            "relative_tau": 0.01,
            "topics": "specific",
        },
    ]):
        raise ValueError("Label-ITAR base regularizers differ from D-115")
    if label_itar["method_id"] != "label-itar":
        raise ValueError("unknown Label-ITAR method ID")
    core_external = _object(
        label_itar["core_external"],
        {"formula", "name", "rejected"},
        "label_itar.core_external",
    )
    if not _matches_exact(core_external, {
        "formula": 11,
        "name": "ITAR",
        "rejected": {"formula": 12, "name": "ITAR2", "scope": "post-core-only"},
    }):
        raise ValueError("core Label-ITAR must use formula (11) and reject ITAR2")
    topology = _object(
        label_itar["topology"],
        {"background_topics", "specific_topics_source"},
        "label_itar.topology",
    )
    if not _matches_exact(topology, {
        "background_topics": 1,
        "specific_topics_source": "phase-a-foundation.k_ref",
    }):
        raise ValueError("Label-ITAR topology differs from the foundation contract")

    units = _object(label_itar["units"], set(LABEL_ITAR_UNIT_TYPES), "label_itar.units")
    expected_units = {
        "PROBE_FIT": {"collection_passes": 20, "mode": "probe", "seeds": list(SEEDS)},
        "FIXING_TUNE_FIT": {
            "collection_passes": 10,
            "mode": "fixing-tune",
            "seeds": list(SEEDS),
            "weights": list(FIXING_WEIGHTS),
        },
        "EXTERNAL_BASELINE_FIT": {
            "collection_passes": 20,
            "external_weight": 0,
            "mode": "external-baseline",
            "seeds": list(SEEDS),
        },
        "EXTERNAL_TUNE_FIT": {
            "collection_passes": 20,
            "mode": "external-tune",
            "seeds": list(SEEDS),
            "weights": list(EXTERNAL_WEIGHTS),
        },
        "REFERENCE_FIT": {
            "collection_passes_per_round": 20,
            "fresh_model_per_round": True,
            "mode": "reference",
            "round_seeds": list(range(20)),
            "rounds": 20,
        },
    }
    for unit_type, required in expected_units.items():
        actual = _object(units[unit_type], set(required), f"label_itar.units.{unit_type}")
        if not _matches_exact(actual, required):
            raise ValueError(f"{unit_type} schedule differs from D-115")


def _bank_hashes(
    value: Mapping[str, str | None] | None,
) -> dict[str, str | None]:
    if value is None:
        raise ValueError("Label-ITAR units require explicit bank_hashes")
    hashes = _object(value, {"accepted_good", "rejected_bad"}, "bank_hashes")
    normalized: dict[str, str | None] = {}
    for name in ("accepted_good", "rejected_bad"):
        digest = hashes[name]
        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("bank hashes must be lowercase SHA-256 digests or null")
        normalized[name] = digest
    return normalized


def _validate_label_itar_inputs(
    unit_type: str,
    *,
    fixing_weight: int | None,
    external_weight: int | None,
    bank_hashes: Mapping[str, str | None],
) -> None:
    good = bank_hashes["accepted_good"]
    bad = bank_hashes["rejected_bad"]
    if unit_type == "PROBE_FIT":
        if fixing_weight is not None or external_weight is not None or good is not None or bad is not None:
            raise ValueError("PROBE_FIT cannot use weights or prior banks")
        return
    if type(fixing_weight) is not int or fixing_weight not in FIXING_WEIGHTS:
        raise ValueError("fixing weight is outside the exact D-115 grid")
    if unit_type != "REFERENCE_FIT" and good is None:
        raise ValueError(f"{unit_type} requires an accepted-good fixing bank")
    if unit_type == "FIXING_TUNE_FIT":
        if external_weight is not None or bad is not None:
            raise ValueError("FIXING_TUNE_FIT accepts only a fixing bank and weight")
    elif unit_type == "EXTERNAL_BASELINE_FIT":
        if type(external_weight) is not int or external_weight != 0:
            raise ValueError("EXTERNAL_BASELINE_FIT requires external_weight=0")
    elif unit_type in {"EXTERNAL_TUNE_FIT", "REFERENCE_FIT"}:
        if type(external_weight) is not int or external_weight not in EXTERNAL_WEIGHTS:
            raise ValueError("external weight is outside the exact D-115 grid")


def _label_itar_regularizers(
    base_regularizers: object,
    collection_passes: object,
    *,
    fixing_weight: int | None,
    external_weight: int | None,
    bank_hashes: Mapping[str, str | None],
) -> list[dict[str, object]]:
    if type(collection_passes) is not int:
        raise ValueError("Label-ITAR collection passes must be an integer")
    active_passes = [1, collection_passes]
    regularizers = []
    for source in base_regularizers:  # type: ignore[union-attr]
        regularizer = _thaw(source)
        regularizer["active_passes"] = active_passes  # type: ignore[index]
        regularizers.append(regularizer)  # type: ignore[arg-type]
    if bank_hashes["accepted_good"] is not None and fixing_weight is not None:
        regularizers.append(
            {
                "absolute_tau": fixing_weight,
                "active_passes": active_passes,
                "bank": "accepted_good",
                "formula": 10,
                "matrices": ["phi"],
                "name": "fix",
                "topics": "accepted-good",
            }
        )
    if external_weight:
        for bank in ("accepted_good", "rejected_bad"):
            if bank_hashes[bank] is not None:
                regularizers.append(
                    {
                        "absolute_tau": external_weight,
                        "active_passes": active_passes,
                        "bank": bank,
                        "formula": 11,
                        "matrices": ["phi"],
                        "name": "external-filter",
                        "topics": "active-specific",
                        "variant": "ITAR",
                    }
                )
    return regularizers


def _candidate_configurations() -> list[dict[str, object]]:
    no_schedule_change = {"reinitialize": False}
    all_passes = [1, 20]
    late_passes = [11, 20]

    def regularizer(
        name: str,
        matrices: list[str],
        topics: str,
        tau: float,
        active_passes: list[int],
        *,
        gamma: int | None = None,
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "active_passes": active_passes,
            "matrices": matrices,
            "name": name,
            "relative_tau": tau,
            "topics": topics,
        }
        if gamma is not None:
            result["gamma"] = gamma
        return result

    smooth = lambda: regularizer(  # noqa: E731 - compact declarative factory
        "smooth", ["phi", "theta"], "background", 0.05, all_passes
    )
    sparse = lambda passes=all_passes: regularizer(  # noqa: E731
        "sparse", ["phi", "theta"], "specific", -0.05, passes
    )
    decorrelate = lambda: regularizer(  # noqa: E731
        "decorrelate", ["phi"], "specific", 0.01, all_passes, gamma=0
    )
    no_background = {"background_topics": 0, "specific_topics": 20}
    with_background = {"background_topics": 1, "specific_topics": 20}
    return [
        {
            "id": "plsa",
            "lda_priors": None,
            "regularizers": [],
            "schedule": no_schedule_change,
            "topology": no_background,
        },
        {
            "id": "lda-asymmetric",
            "lda_priors": {
                "alpha": {"formula": "normalize(1/(t+sqrt(K)))", "sum": 1},
                "eta": {"formula": "1/K", "value_at_k20": 0.05},
                "kind": "absolute",
            },
            "regularizers": [],
            "schedule": no_schedule_change,
            "topology": no_background,
        },
        {
            "id": "lda-symmetric",
            "lda_priors": {
                "alpha": {"formula": "1/K", "value_at_k20": 0.05},
                "eta": {"formula": "1/K", "value_at_k20": 0.05},
                "kind": "absolute",
            },
            "regularizers": [],
            "schedule": no_schedule_change,
            "topology": no_background,
        },
        {
            "id": "lda-heuristic",
            "lda_priors": {
                "alpha": {"formula": "50/K", "value_at_k20": 2.5},
                "eta": {"formula": "constant", "value": 0.01},
                "kind": "absolute",
            },
            "regularizers": [],
            "schedule": no_schedule_change,
            "topology": no_background,
        },
        {
            "id": "sparse-artm-background",
            "lda_priors": None,
            "regularizers": [smooth(), sparse()],
            "schedule": no_schedule_change,
            "topology": with_background,
        },
        {
            "id": "decorrelated-plsa",
            "lda_priors": None,
            "regularizers": [decorrelate()],
            "schedule": no_schedule_change,
            "topology": no_background,
        },
        {
            "id": "combined-artm-v1",
            "lda_priors": None,
            "regularizers": [smooth(), sparse(), decorrelate()],
            "schedule": no_schedule_change,
            "topology": with_background,
        },
        {
            "id": "combined-artm-v2",
            "lda_priors": None,
            "regularizers": [smooth(), sparse(late_passes), decorrelate()],
            "schedule": {"reinitialize": False, "sparsity_starts_at_pass": 11},
            "topology": with_background,
        },
    ]


def _object(value: object, keys: set[str], name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{name} keys do not match schema")
    return value


def _matches_exact(actual: object, expected: object) -> bool:
    if isinstance(expected, Mapping):
        return (
            isinstance(actual, Mapping)
            and set(actual) == set(expected)
            and all(_matches_exact(actual[key], item) for key, item in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _matches_exact(actual_item, expected_item)
                for actual_item, expected_item in zip(actual, expected, strict=True)
            )
        )
    return type(actual) is type(expected) and actual == expected


def _array(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value
