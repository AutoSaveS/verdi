"""Tensor and scalar contracts shared by the VERDI model stages.

Every helper raises :class:`verdi.errors.ModelError` naming the stage, the
offending argument and the observed shape or value. The stages call them
before computation so a malformed batch, an empty valid-pixel set or a
non-finite input fails deterministically instead of silently producing NaN
losses later.
"""

from __future__ import annotations

import math
import numbers
from typing import Optional, Sequence, Tuple

import torch

from ..errors import ModelError


def require_tensor(value: object, *, name: str, stage: str) -> torch.Tensor:
    """Return ``value`` if it is a tensor, else raise :class:`ModelError`."""
    if not isinstance(value, torch.Tensor):
        raise ModelError(
            f"{name} must be a torch.Tensor, got {type(value).__name__}",
            stage=stage,
            field=name,
        )
    return value


def require_shape(
    value: object,
    *,
    name: str,
    stage: str,
    ndim: Optional[int] = None,
    shape: Optional[Sequence[Optional[int]]] = None,
    min_batch: int = 1,
) -> torch.Tensor:
    """Return ``value`` as a tensor with the requested rank and shape.

    ``shape`` entries set to ``None`` are wildcards. With ``min_batch > 0``
    the tensor must carry a non-empty leading batch dimension, so an empty
    batch is rejected before any reduction divides or averages over it.
    """
    tensor = require_tensor(value, name=name, stage=stage)
    if min_batch > 0 and tensor.ndim == 0:
        raise ModelError(
            f"{name} must be a batched tensor, got a scalar",
            stage=stage,
            field=name,
        )
    if ndim is not None and tensor.ndim != ndim:
        raise ModelError(
            f"{name} must be a {ndim}-D tensor, got shape {tuple(tensor.shape)}",
            stage=stage,
            field=name,
            value=tuple(tensor.shape),
        )
    if shape is not None:
        expected = tuple("?" if item is None else int(item) for item in shape)
        if tensor.ndim != len(shape) or any(
            wanted is not None and actual != wanted
            for actual, wanted in zip(tensor.shape, shape)
        ):
            raise ModelError(
                f"{name} must have shape {expected}, got {tuple(tensor.shape)}",
                stage=stage,
                field=name,
                value=tuple(tensor.shape),
            )
    if min_batch > 0 and tensor.ndim >= 1 and tensor.shape[0] < min_batch:
        raise ModelError(
            f"{name} must have at least {min_batch} batch element(s), "
            f"got shape {tuple(tensor.shape)}",
            stage=stage,
            field=name,
            value=tuple(tensor.shape),
        )
    return tensor


def require_same_shape(
    a: object,
    aname: str,
    b: object,
    bname: str,
    *,
    stage: str,
    ndim: Optional[int] = None,
    min_batch: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``a, b`` after checking that both tensors have the same shape."""
    left = require_shape(a, name=aname, stage=stage, ndim=ndim, min_batch=min_batch)
    right = require_tensor(b, name=bname, stage=stage)
    if tuple(left.shape) != tuple(right.shape):
        raise ModelError(
            f"{bname} must match {aname} shape {tuple(left.shape)}, "
            f"got {tuple(right.shape)}",
            stage=stage,
            field=bname,
            value=tuple(right.shape),
        )
    return left, right


def require_batch(
    value: object,
    *,
    name: str,
    stage: str,
    batch_size: int,
) -> torch.Tensor:
    """Return ``value`` if its leading dimension equals ``batch_size``."""
    tensor = require_shape(value, name=name, stage=stage, min_batch=0)
    if tensor.ndim == 0:
        raise ModelError(
            f"{name} must carry a batch dimension of size {batch_size}, got a scalar",
            stage=stage,
            field=name,
        )
    if tensor.shape[0] != batch_size:
        raise ModelError(
            f"{name} has batch size {tensor.shape[0]}, expected {batch_size}",
            stage=stage,
            field=name,
            value=tuple(tensor.shape),
        )
    return tensor


def require_finite(value: object, *, name: str, stage: str) -> torch.Tensor:
    """Return ``value`` as a tensor whose floating entries are all finite."""
    tensor = require_tensor(value, name=name, stage=stage)
    if tensor.is_floating_point() or tensor.is_complex():
        if not bool(torch.isfinite(tensor).all()):
            raise ModelError(
                f"{name} contains NaN or infinite values",
                stage=stage,
                field=name,
                value=tuple(tensor.shape),
            )
    return tensor


def require_finite_loss(value: object, *, name: str, stage: str) -> torch.Tensor:
    """Return a loss tensor, raising when any entry is NaN or infinite."""
    tensor = require_tensor(value, name=name, stage=stage)
    if not bool(torch.isfinite(tensor).all()):
        location = tuple(tensor.shape) if tensor.ndim else None
        raise ModelError(
            f"{name} is not finite (NaN or inf); check the stage inputs and loss weights",
            stage=stage,
            field=name,
            value=location,
        )
    return tensor


def require_positive_int(
    value: object,
    *,
    name: str,
    stage: str,
    minimum: int = 1,
) -> int:
    """Return ``value`` as an integer of at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ModelError(
            f"{name} must be an integer >= {minimum}, got {value!r} "
            f"({type(value).__name__})",
            stage=stage,
            field=name,
        )
    number = int(value)
    if number < minimum:
        raise ModelError(
            f"{name} must be an integer >= {minimum}, got {number}",
            stage=stage,
            field=name,
            value=number,
        )
    return number


def require_real(
    value: object,
    *,
    name: str,
    stage: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    exclusive_min: bool = False,
    exclusive_max: bool = False,
) -> float:
    """Return ``value`` as a finite real number inside the requested bounds."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ModelError(
            f"{name} must be a real number, got {value!r} ({type(value).__name__})",
            stage=stage,
            field=name,
        )
    number = float(value)
    if not math.isfinite(number):
        raise ModelError(
            f"{name} must be a finite number, got {value!r}",
            stage=stage,
            field=name,
        )
    if minimum is not None and (
        number <= minimum if exclusive_min else number < minimum
    ):
        relation = ">" if exclusive_min else ">="
        raise ModelError(
            f"{name} must be {relation} {minimum:g}, got {number:g}",
            stage=stage,
            field=name,
            value=number,
        )
    if maximum is not None and (
        number >= maximum if exclusive_max else number > maximum
    ):
        relation = "<" if exclusive_max else "<="
        raise ModelError(
            f"{name} must be {relation} {maximum:g}, got {number:g}",
            stage=stage,
            field=name,
            value=number,
        )
    return number


def require_unit_interval(value: object, *, name: str, stage: str) -> float:
    """Return ``value`` as a finite proportion in ``[0, 1]``."""
    return require_real(value, name=name, stage=stage, minimum=0.0, maximum=1.0)


def require_integer_tensor(
    value: object,
    *,
    name: str,
    stage: str,
    ndim: int = 1,
    min_batch: int = 0,
) -> torch.Tensor:
    """Return ``value`` if it is an integer tensor of the requested rank."""
    tensor = require_shape(
        value, name=name, stage=stage, ndim=ndim, min_batch=min_batch
    )
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise ModelError(
            f"{name} must be an integer tensor, got dtype {tensor.dtype}",
            stage=stage,
            field=name,
            value=str(tensor.dtype),
        )
    return tensor
