#!/usr/bin/env python3
"""Fail-closed functional compatibility probe for candidate topic-model pins."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Callable, Iterator


EXPECTED_PYTHON = (3, 11, 15)
EXPECTED_DISTRIBUTIONS = {"bigartm10": "0.10.1", "topicnet": "0.9.0"}
PUBLIC_APIS = (
    ("Dataset", "topicnet.cooking_machine", ("Dataset",)),
    ("TopicModel", "topicnet.cooking_machine.models", ("TopicModel",)),
    ("BaseScore", "topicnet.cooking_machine.models", ("BaseScore",)),
    (
        "BaseRegularizer",
        "topicnet.cooking_machine.models.base_regularizer",
        ("BaseRegularizer",),
    ),
)
DIRECT_ARTM_APIS = (("ARTM", "artm", ("ARTM",)),)
REQUIRED_INTERNALS = (
    ("TopicModel._fit", "topicnet.cooking_machine.models.topic_model", ("TopicModel", "_fit")),
    ("TopicModel.save", "topicnet.cooking_machine.models.topic_model", ("TopicModel", "save")),
    ("TopicModel.load", "topicnet.cooking_machine.models.topic_model", ("TopicModel", "load")),
    (
        "TopicModel.__getattr__",
        "topicnet.cooking_machine.models.topic_model",
        ("TopicModel", "__getattr__"),
    ),
    (
        "BaseRegularizer.attach",
        "topicnet.cooking_machine.models.base_regularizer",
        ("BaseRegularizer", "attach"),
    ),
    (
        "BaseRegularizer.grad",
        "topicnet.cooking_machine.models.base_regularizer",
        ("BaseRegularizer", "grad"),
    ),
    ("BaseScore.call", "topicnet.cooking_machine.models.base_score", ("BaseScore", "call")),
)
FUNCTIONAL_CHECK_NAMES = (
    "minimal_custom_score",
    "minimal_custom_regularizer",
    "tiny_fit",
    "save_load_transform",
    "repeated_dictionary_ordering_and_hash",
    "deterministic_numeric_export",
)
SYNTHETIC_VW = """doc_1 |@text alpha:3 beta:2
doc_2 |@text alpha:2 gamma:3
doc_3 |@text beta:3 gamma:2
doc_4 |@text delta:3 epsilon:2
doc_5 |@text delta:2 zeta:3
doc_6 |@text epsilon:3 zeta:2
"""


class _FunctionalCheckError(RuntimeError):
    def __init__(self, check: str, error: Exception | str) -> None:
        self.check = check
        detail = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        super().__init__(detail)


def run_probe(
    *,
    python_version: tuple[int, int, int] | None = None,
    distribution_version: Callable[[str], str] = version,
    module_importer: Callable[[str], object] = import_module,
    functional_runner: Callable[[], list[dict[str, object]]] | None = None,
) -> dict[str, object]:
    """Check exact pins, required APIs, and the isolated tiny functional path."""

    observed_python = python_version or tuple(sys.version_info[:3])
    environment_checks: list[dict[str, object]] = [
        {
            "check": "python",
            "expected": ".".join(map(str, EXPECTED_PYTHON)),
            "observed": ".".join(map(str, observed_python)),
            "status": "PASS" if observed_python == EXPECTED_PYTHON else "FAIL",
        }
    ]
    for distribution, expected in EXPECTED_DISTRIBUTIONS.items():
        try:
            observed = distribution_version(distribution)
        except PackageNotFoundError:
            observed = None
        except Exception as error:  # dependency metadata is an external boundary
            observed = f"ERROR: {type(error).__name__}: {error}"
        environment_checks.append(
            {
                "check": f"distribution:{distribution}",
                "expected": expected,
                "observed": observed,
                "status": "PASS" if observed == expected else "FAIL",
            }
        )

    environment_passed = all(check["status"] == "PASS" for check in environment_checks)
    if environment_passed:
        public_checks = _check_symbols(PUBLIC_APIS, module_importer)
        artm_checks = _check_symbols(DIRECT_ARTM_APIS, module_importer)
        internal_checks = _check_symbols(REQUIRED_INTERNALS, module_importer)
    else:
        public_checks = _not_run_symbols(PUBLIC_APIS, "environment mismatch")
        artm_checks = _not_run_symbols(DIRECT_ARTM_APIS, "environment mismatch")
        internal_checks = _not_run_symbols(REQUIRED_INTERNALS, "environment mismatch")

    api_passed = environment_passed and all(
        check["status"] == "PASS"
        for check in public_checks + artm_checks + internal_checks
    )
    if not api_passed:
        reason = "environment mismatch" if not environment_passed else "API mismatch"
        functional_checks = _not_run_functional(reason)
    else:
        runner = functional_runner or _run_functional_checks
        try:
            functional_checks = _validate_functional_checks(runner())
        except Exception as error:  # model execution is the probed external boundary
            functional_checks = _failed_functional(error)

    functional_passed = api_passed and all(
        check["status"] == "PASS" for check in functional_checks
    )
    if not environment_passed:
        status = "BLOCKED_ENVIRONMENT"
    elif not api_passed:
        status = "BLOCKED_API"
    elif not functional_passed:
        status = "BLOCKED_FUNCTIONAL"
    else:
        status = "PASS"

    return {
        "artm_direct_api": artm_checks,
        "environment": environment_checks,
        "freeze_a_compatible": functional_passed,
        "functional_checks": functional_checks,
        "probe_scope_passed": functional_passed,
        "public_topicnet_api": public_checks,
        "required_internals": internal_checks,
        "schema_version": "intracoh-topic-model-compatibility-probe-2",
        "status": status,
    }


def _run_functional_checks() -> list[dict[str, object]]:
    """Exercise TopicNet/BigARTM only after the environment and API gates pass."""

    np = import_module("numpy")
    artm = import_module("artm")
    Dataset = getattr(import_module("topicnet.cooking_machine"), "Dataset")
    models = import_module("topicnet.cooking_machine.models")
    BaseScore = getattr(models, "BaseScore")
    TopicModel = getattr(models, "TopicModel")
    BaseRegularizer = getattr(
        import_module("topicnet.cooking_machine.models.base_regularizer"),
        "BaseRegularizer",
    )

    class CompatibilityScore(BaseScore):
        def __init__(self) -> None:
            super().__init__(name="compatibility_score")
            self.call_count = 0
            self.outputs: list[float] = []

        def call(self, model, **kwargs) -> float:
            with _functional_stage("minimal_custom_score"):
                self.call_count += 1
                output = float(model.get_phi().to_numpy().sum())
                self.outputs.append(output)
                return output

    class CompatibilityRegularizer(BaseRegularizer):
        def __init__(self) -> None:
            super().__init__(name="compatibility_regularizer", tau=0.0)
            self.attach_count = 0
            self.grad_count = 0
            self.outputs: list[float] = []

        def attach(self, model) -> None:
            with _functional_stage("minimal_custom_regularizer"):
                super().attach(model)
                self.attach_count += 1

        def grad(self, pwt, nwt):
            with _functional_stage("minimal_custom_regularizer"):
                self.grad_count += 1
                output = np.zeros_like(pwt.to_numpy(dtype=float))
                self.outputs.append(float(output.sum()))
                return output

    with TemporaryDirectory(prefix="intracoh-topic-model-probe-") as temporary:
        root = Path(temporary)
        with _functional_stage("repeated_dictionary_ordering_and_hash"):
            collection = root / "tiny.vw"
            collection.write_text(SYNTHETIC_VW, encoding="utf-8")
            first_dataset = Dataset(
                str(collection),
                internals_folder_path=str(root / "first-internals"),
                batch_size=6,
            )
            second_dataset = Dataset(
                str(collection),
                internals_folder_path=str(root / "second-internals"),
                batch_size=6,
            )
            first_identity = _dictionary_identity(first_dataset.get_dictionary())
            second_identity = _dictionary_identity(second_dataset.get_dictionary())
            first_dictionary_hash = sha256(_canonical_json_bytes(first_identity)).hexdigest()
            second_dictionary_hash = sha256(
                _canonical_json_bytes(second_identity)
            ).hexdigest()
            _require(
                first_identity == second_identity
                and first_dictionary_hash == second_dictionary_hash,
                "repeated_dictionary_ordering_and_hash",
                "independent dictionary identities or hashes differ",
            )

        with _functional_stage("minimal_custom_score"):
            score = CompatibilityScore()
        with _functional_stage("minimal_custom_regularizer"):
            regularizer = CompatibilityRegularizer()
        with _functional_stage("tiny_fit"):
            artm_model = artm.ARTM(
                num_topics=2,
                num_processors=1,
                num_document_passes=1,
                dictionary=first_dataset.get_dictionary(),
                seed=20_260_825,
                theta_columns_naming="title",
            )
            topic_model = TopicModel(
                artm_model,
                model_id="compatibility-probe",
                custom_scores={score._name: score},
                custom_regularizers={regularizer.name: regularizer},
            )
            topic_model._fit(first_dataset.get_batch_vectorizer(), num_iterations=2)
            original_phi_frame = topic_model.get_phi()
            original_theta_frame = topic_model.get_theta(dataset=first_dataset)
            _require(
                len(original_phi_frame.index) > 0
                and len(original_phi_frame.columns) > 0
                and len(original_theta_frame.index) > 0
                and len(original_theta_frame.columns) > 0,
                "tiny_fit",
                "fit produced an empty Phi or Theta matrix",
            )

        with _functional_stage("minimal_custom_score"):
            _require(
                score.call_count == 2
                and len(score.value) == 2
                and all(np.isfinite(score.outputs)),
                "minimal_custom_score",
                "custom score was not called twice with finite output",
            )
        with _functional_stage("minimal_custom_regularizer"):
            _require(
                regularizer.attach_count == 1
                and regularizer.grad_count == 2
                and all(np.isfinite(regularizer.outputs)),
                "minimal_custom_regularizer",
                "custom regularizer attach/grad counts or output are invalid",
            )

        with _functional_stage("save_load_transform"):
            save_path = root / "saved-model"
            topic_model.save(str(save_path), theta=True, dataset=first_dataset)
            loaded_model = TopicModel.load(str(save_path))
            loaded_phi_frame = loaded_model.get_phi()
            loaded_theta_frame = loaded_model.get_theta(dataset=first_dataset)
            _require(
                len(loaded_phi_frame.index) > 0
                and len(loaded_phi_frame.columns) > 0
                and len(loaded_theta_frame.index) > 0
                and len(loaded_theta_frame.columns) > 0,
                "save_load_transform",
                "loaded model produced an empty Phi or Theta matrix",
            )

        with _functional_stage("deterministic_numeric_export"):
            original_phi = _canonical_matrix(original_phi_frame, np)
            original_theta = _canonical_matrix(original_theta_frame, np)
            loaded_phi = _canonical_matrix(loaded_phi_frame, np)
            loaded_theta = _canonical_matrix(loaded_theta_frame, np)
            repeated_phi = _canonical_matrix(topic_model.get_phi(), np)
            repeated_theta = _canonical_matrix(
                topic_model.get_theta(dataset=first_dataset), np
            )
            _require(
                original_phi == loaded_phi == repeated_phi
                and original_theta == loaded_theta == repeated_theta,
                "deterministic_numeric_export",
                "canonical Phi or Theta labels/bytes differ after load or repeated export",
            )

    return [
        {
            "check": "minimal_custom_score",
            "call_count": score.call_count,
            "outputs": score.outputs,
            "status": "PASS",
        },
        {
            "attach_count": regularizer.attach_count,
            "check": "minimal_custom_regularizer",
            "grad_count": regularizer.grad_count,
            "outputs": regularizer.outputs,
            "status": "PASS",
        },
        {
            "check": "tiny_fit",
            "collection_passes": 2,
            "documents": 6,
            "num_processors": 1,
            "seed": 20_260_825,
            "status": "PASS",
            "topics": 2,
        },
        {"check": "save_load_transform", "status": "PASS"},
        {
            "check": "repeated_dictionary_ordering_and_hash",
            "entries": len(first_identity),
            "sha256": first_dictionary_hash,
            "status": "PASS",
        },
        {
            "check": "deterministic_numeric_export",
            "phi_sha256": sha256(original_phi[2]).hexdigest(),
            "status": "PASS",
            "theta_sha256": sha256(original_theta[2]).hexdigest(),
        },
    ]


def _dictionary_identity(dictionary) -> list[dict[str, str]]:
    data = dictionary._master.get_dictionary(dictionary._name)
    return [
        {"class_id": class_id, "token": token}
        for class_id, token in zip(data.class_id, data.token)
    ]


def _canonical_matrix(frame, np) -> tuple[tuple[str, ...], tuple[str, ...], bytes]:
    row_labels = tuple(_canonical_label(label) for label in frame.index)
    column_labels = tuple(_canonical_label(label) for label in frame.columns)
    row_order = sorted(range(len(row_labels)), key=row_labels.__getitem__)
    column_order = sorted(range(len(column_labels)), key=column_labels.__getitem__)
    values = frame.iloc[row_order, column_order].to_numpy(dtype="<f8", copy=True)
    if not np.isfinite(values).all():
        raise ValueError("canonical matrix contains a non-finite value")
    return (
        tuple(row_labels[index] for index in row_order),
        tuple(column_labels[index] for index in column_order),
        np.ascontiguousarray(values, dtype="<f8").tobytes(order="C"),
    )


def _canonical_label(label: object) -> str:
    if isinstance(label, tuple):
        return "\u0000".join(str(component) for component in label)
    return str(label)


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


@contextmanager
def _functional_stage(check: str) -> Iterator[None]:
    try:
        yield
    except _FunctionalCheckError:
        raise
    except Exception as error:
        raise _FunctionalCheckError(check, error) from error


def _require(condition: object, check: str, detail: str) -> None:
    if not condition:
        raise _FunctionalCheckError(check, detail)


def _validate_functional_checks(checks: list[dict[str, object]]) -> list[dict[str, object]]:
    names = [check.get("check") for check in checks]
    if names != list(FUNCTIONAL_CHECK_NAMES):
        raise ValueError("functional runner returned an invalid ordered check set")
    if any(check.get("status") not in {"PASS", "FAIL"} for check in checks):
        raise ValueError("functional runner returned an invalid status")
    return checks


def _failed_functional(error: Exception) -> list[dict[str, object]]:
    detail = (
        str(error)
        if isinstance(error, _FunctionalCheckError)
        else f"{type(error).__name__}: {error}"
    )
    failed_check = (
        error.check
        if isinstance(error, _FunctionalCheckError)
        and error.check in FUNCTIONAL_CHECK_NAMES
        else "tiny_fit"
    )
    return [
        {
            "check": name,
            "detail": detail if name == failed_check else "functional path aborted",
            "status": "FAIL" if name == failed_check else "NOT_RUN",
        }
        for name in FUNCTIONAL_CHECK_NAMES
    ]


def _not_run_functional(detail: str) -> list[dict[str, object]]:
    return [
        {"check": name, "detail": detail, "status": "NOT_RUN"}
        for name in FUNCTIONAL_CHECK_NAMES
    ]


def _check_symbols(
    specifications: tuple[tuple[str, str, tuple[str, ...]], ...],
    module_importer: Callable[[str], object],
) -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []
    for name, module_name, attributes in specifications:
        try:
            value = module_importer(module_name)
            for attribute in attributes:
                value = getattr(value, attribute)
        except Exception as error:  # imports are the probed external boundary
            checks.append(
                {
                    "check": name,
                    "detail": f"{type(error).__name__}: {error}",
                    "status": "FAIL",
                }
            )
        else:
            checks.append({"check": name, "status": "PASS"})
    return checks


def _not_run_symbols(
    specifications: tuple[tuple[str, str, tuple[str, ...]], ...], detail: str
) -> list[dict[str, object]]:
    return [
        {"check": name, "detail": detail, "status": "NOT_RUN"}
        for name, _, _ in specifications
    ]


def main() -> int:
    """Print one canonical report and succeed only after every freeze gate passes."""

    report = run_probe()
    sys.stdout.buffer.write(_canonical_json_bytes(report) + b"\n")
    passed = report["freeze_a_compatible"] is True and report["status"] == "PASS"
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
