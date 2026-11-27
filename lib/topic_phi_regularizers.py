"""Strict Phi-bank boundary and core Label-ITAR regularizers."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from numbers import Real
from typing import Sequence

import numpy as np
import pandas as pd
from topicnet.cooking_machine.models.base_regularizer import BaseRegularizer

from .data_protocol import canonical_json_bytes


_NORMALIZATION_ATOL = 1e-6


@dataclass(frozen=True, slots=True, init=False)
class PhiBank:
    """An immutable, ordered collection of normalized saved Phi columns."""

    dictionary_identity: tuple[tuple[str, str], ...]
    main_modality: str
    topic_ids: tuple[str, ...]
    canonical_sha256: str
    _shape: tuple[int, int]
    _values_bytes: bytes

    def __init__(
        self,
        phi: pd.DataFrame,
        *,
        dictionary_identity: Sequence[tuple[str, str]],
        main_modality: str,
    ) -> None:
        identity = _dictionary_identity(dictionary_identity, main_modality)
        observed_identity = _frame_identity(phi, "Phi bank")
        topic_ids = _topic_ids(phi.columns, "Phi bank topic IDs")
        if observed_identity != identity:
            raise ValueError("Phi bank rows differ from the ordered dictionary identity")
        values = _matrix_values(phi, "Phi bank")
        if np.any(np.abs(values.sum(axis=0) - 1.0) > _NORMALIZATION_ATOL):
            raise ValueError("each Phi bank column must already be normalized")

        values_bytes = np.asarray(values, dtype="<f8", order="C").tobytes(order="C")
        identity_payload = {
            "dictionary_identity": [
                {"class_id": class_id, "token": token}
                for class_id, token in identity
            ],
            "main_modality": main_modality,
            "topic_ids": list(topic_ids),
        }
        digest = sha256(canonical_json_bytes(identity_payload) + b"\n" + values_bytes)

        object.__setattr__(self, "dictionary_identity", identity)
        object.__setattr__(self, "main_modality", main_modality)
        object.__setattr__(self, "topic_ids", topic_ids)
        object.__setattr__(self, "canonical_sha256", digest.hexdigest())
        object.__setattr__(self, "_shape", values.shape)
        object.__setattr__(self, "_values_bytes", values_bytes)

    @property
    def values(self) -> np.ndarray:
        """Return a read-only little-endian float64 view of the saved values."""

        return np.frombuffer(self._values_bytes, dtype="<f8").reshape(self._shape)


class WeightedPhiFixingRegularizer(BaseRegularizer):
    """Apply the formula-(10) fixing gradient to named specific topics."""

    def __init__(
        self,
        name: str,
        tau: float,
        bank: PhiBank,
        *,
        fixed_topic_ids: Sequence[str],
        specific_topic_ids: Sequence[str],
        background_topic_ids: Sequence[str],
    ) -> None:
        _regularizer_name(name)
        coefficient = _tau(tau)
        if not isinstance(bank, PhiBank):
            raise TypeError("bank must be a PhiBank")
        specific, background = _model_topics(
            specific_topic_ids, background_topic_ids
        )
        fixed = _targets(fixed_topic_ids, specific, background, "fixed_topic_ids")
        if fixed != bank.topic_ids:
            raise ValueError(
                "fixed_topic_ids must exactly match the ordered Phi bank topic IDs"
            )
        super().__init__(name=name, tau=coefficient)
        self._bank = bank
        self._topic_ids = specific + background
        self._target_indices: tuple[int, ...] | None = None

    def attach(self, model: object) -> None:
        super().attach(model)
        phi = model.get_phi()
        _validate_model_frame(phi, self._bank, self._topic_ids, "attached model Phi")
        self._target_indices = tuple(
            self._topic_ids.index(topic_id) for topic_id in self._bank.topic_ids
        )

    def grad(self, pwt: pd.DataFrame, nwt: pd.DataFrame) -> np.ndarray:
        if self._target_indices is None:
            raise RuntimeError("regularizer must be attached before grad")
        _validate_gradient_frames(pwt, nwt, self._bank, self._topic_ids)
        gradient = np.zeros(pwt.shape, dtype=np.float64)
        gradient[:, self._target_indices] = self._bank.values
        return self.tau * gradient


class ExternalPhiFilterRegularizer(BaseRegularizer):
    """Apply the formula-(11) external filter to named active specific topics."""

    def __init__(
        self,
        name: str,
        tau: float,
        bank: PhiBank,
        *,
        fixed_topic_ids: Sequence[str],
        active_topic_ids: Sequence[str],
        specific_topic_ids: Sequence[str],
        background_topic_ids: Sequence[str],
        variant: str = "ITAR",
    ) -> None:
        _regularizer_name(name)
        coefficient = _tau(tau)
        if not isinstance(bank, PhiBank):
            raise TypeError("bank must be a PhiBank")
        if variant != "ITAR":
            raise ValueError("only formula-(11) ITAR filtering is supported; ITAR2 is not")
        specific, background = _model_topics(
            specific_topic_ids, background_topic_ids
        )
        fixed = _targets(fixed_topic_ids, specific, background, "fixed_topic_ids")
        active = _targets(
            active_topic_ids, specific, background, "active_topic_ids"
        )
        fixed_set = set(fixed)
        expected_active = tuple(
            topic_id for topic_id in specific if topic_id not in fixed_set
        )
        if active != expected_active:
            raise ValueError(
                "active_topic_ids must exactly match the ordered complement of "
                "fixed_topic_ids in specific_topic_ids"
            )
        super().__init__(name=name, tau=coefficient)
        self._bank = bank
        self._topic_ids = specific + background
        self._active_topic_ids = active
        self._target_indices: tuple[int, ...] | None = None

    def attach(self, model: object) -> None:
        super().attach(model)
        phi = model.get_phi()
        _validate_model_frame(phi, self._bank, self._topic_ids, "attached model Phi")
        self._target_indices = tuple(
            self._topic_ids.index(topic_id) for topic_id in self._active_topic_ids
        )

    def grad(self, pwt: pd.DataFrame, nwt: pd.DataFrame) -> np.ndarray:
        if self._target_indices is None:
            raise RuntimeError("regularizer must be attached before grad")
        _validate_gradient_frames(pwt, nwt, self._bank, self._topic_ids)
        gradient = np.zeros(pwt.shape, dtype=np.float64)
        bank_sum = self._bank.values.sum(axis=1, keepdims=True)
        gradient[:, self._target_indices] = (
            pwt.to_numpy(dtype=np.float64)[:, self._target_indices] * bank_sum
        )
        return -self.tau * gradient


class BankMeanExternalPhiFilterRegularizer(ExternalPhiFilterRegularizer):
    """Apply formula (11) using the arithmetic mean of one Phi bank."""

    def __init__(
        self,
        name: str,
        tau: float,
        bank: PhiBank,
        *,
        fixed_topic_ids: Sequence[str],
        active_topic_ids: Sequence[str],
        specific_topic_ids: Sequence[str],
        background_topic_ids: Sequence[str],
        variant: str = "ITAR_BANK_MEAN",
    ) -> None:
        if variant != "ITAR_BANK_MEAN":
            raise ValueError("bank-mean external filtering requires ITAR_BANK_MEAN")
        super().__init__(
            name,
            tau,
            bank,
            fixed_topic_ids=fixed_topic_ids,
            active_topic_ids=active_topic_ids,
            specific_topic_ids=specific_topic_ids,
            background_topic_ids=background_topic_ids,
        )

    def grad(self, pwt: pd.DataFrame, nwt: pd.DataFrame) -> np.ndarray:
        if self._target_indices is None:
            raise RuntimeError("regularizer must be attached before grad")
        _validate_gradient_frames(pwt, nwt, self._bank, self._topic_ids)
        gradient = np.zeros(pwt.shape, dtype=np.float64)
        bank_mean = self._bank.values.sum(axis=1, keepdims=True) / len(
            self._bank.topic_ids
        )
        gradient[:, self._target_indices] = (
            pwt.to_numpy(dtype=np.float64)[:, self._target_indices] * bank_mean
        )
        return -self.tau * gradient


def _dictionary_identity(
    value: Sequence[tuple[str, str]], main_modality: str
) -> tuple[tuple[str, str], ...]:
    if (
        not isinstance(main_modality, str)
        or not main_modality.startswith("@")
        or any(character.isspace() for character in main_modality)
    ):
        raise ValueError("main_modality must be one non-empty VW modality name")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError("dictionary_identity must be a non-empty ordered sequence")
    identity: list[tuple[str, str]] = []
    for row in value:
        if (
            not isinstance(row, tuple)
            or len(row) != 2
            or not isinstance(row[0], str)
            or row[0] != main_modality
            or not isinstance(row[1], str)
            or not row[1]
        ):
            raise ValueError(
                "dictionary identity rows must be exact main-modality (class_id, token) tuples"
            )
        identity.append(row)
    if len(set(identity)) != len(identity):
        raise ValueError("dictionary_identity contains duplicate rows")
    return tuple(identity)


def _topic_ids(value: Sequence[object], label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be an ordered sequence")
    ids = tuple(value)
    if not ids or any(
        not isinstance(topic_id, str) or not topic_id.strip() for topic_id in ids
    ):
        raise ValueError(f"{label} must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label} contain duplicates")
    return ids


def _model_topics(
    specific_topic_ids: Sequence[str], background_topic_ids: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    specific = _topic_ids(specific_topic_ids, "specific_topic_ids")
    if isinstance(background_topic_ids, (str, bytes)):
        raise ValueError("background_topic_ids must be an ordered sequence")
    background = tuple(background_topic_ids)
    if background:
        background = _topic_ids(background, "background_topic_ids")
    if set(specific).intersection(background):
        raise ValueError("specific and background topic IDs must not overlap")
    return specific, background


def _targets(
    value: Sequence[str],
    specific: tuple[str, ...],
    background: tuple[str, ...],
    label: str,
) -> tuple[str, ...]:
    targets = _topic_ids(value, label)
    if set(targets).intersection(background):
        raise ValueError(f"{label} must not target background topics")
    if any(topic_id not in specific for topic_id in targets):
        raise ValueError(f"{label} must contain only configured specific topics")
    return targets


def _regularizer_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("regularizer name must be a non-empty string")


def _tau(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("tau must be a real number")
    coefficient = float(value)
    if not np.isfinite(coefficient) or coefficient < 0.0:
        raise ValueError("tau must be finite and non-negative")
    return coefficient


def _frame_identity(frame: pd.DataFrame, label: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a pandas DataFrame")
    identity: list[tuple[str, str]] = []
    for row in frame.index:
        if (
            not isinstance(row, tuple)
            or len(row) != 2
            or not all(isinstance(part, str) for part in row)
        ):
            raise ValueError(f"{label} must have exact (class_id, token) rows")
        identity.append(row)
    return tuple(identity)


def _matrix_values(frame: pd.DataFrame, label: str) -> np.ndarray:
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError(f"{label} values must be numeric")
    values = frame.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError(f"{label} values must be finite and non-negative")
    return values


def _validate_model_frame(
    frame: pd.DataFrame,
    bank: PhiBank,
    topic_ids: tuple[str, ...],
    label: str,
) -> None:
    if _frame_identity(frame, label) != bank.dictionary_identity:
        raise ValueError(f"{label} rows differ from the Phi bank dictionary identity")
    if tuple(frame.columns) != topic_ids:
        raise ValueError(f"{label} topic order differs from configured topics")
    _matrix_values(frame, label)


def _validate_gradient_frames(
    pwt: pd.DataFrame,
    nwt: pd.DataFrame,
    bank: PhiBank,
    topic_ids: tuple[str, ...],
) -> None:
    _validate_model_frame(pwt, bank, topic_ids, "pwt")
    _validate_model_frame(nwt, bank, topic_ids, "nwt")
