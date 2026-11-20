"""Tensor and scalar contracts shared by the VERDI model stages.

Every helper raises :class:`verdi.errors.ModelError` naming the stage, the
offending argument and the observed shape, dtype, device or value. The stages
call them before computation so a malformed batch, an empty valid-pixel set, a
mixed-precision or cross-device tensor, or a non-finite input fails
deterministically instead of silently producing NaN losses later.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping as AbcMapping
from typing import Callable, Iterable, Optional, Sequence, Tuple

import torch

from ..errors import ModelError


#: Named stages recognised by the model contract helpers.
STAGES: Tuple[str, ...] = ("stage1", "stage2", "stage3", "e2e", "loss")


def require_stage(stage: object, *, name: str = "stage") -> str:
    """Return ``stage`` if it names a recognised model stage."""
    if not isinstance(stage, str) or stage not in STAGES:
        raise ModelError(
            f"{name} must be one of {STAGES}, got {stage!r}",
            stage=stage if isinstance(stage, str) else None,
            field=name,
            value=stage,
        )
    return stage


def require_flag(value: object, *, name: str, stage: str) -> bool:
    """Return ``value`` only when it is a strict ``bool``."""
    if not isinstance(value, bool):
        raise ModelError(
            f"{name} must be True or False, got {value!r} ({type(value).__name__})",
            stage=stage,
            field=name,
            value=value,
        )
    return value


def require_choice(value: object, choices: Iterable[object], *, name: str,
                   stage: str) -> object:
    """Return ``value`` if it equals one of ``choices``."""
    allowed = tuple(choices)
    if not allowed:
        raise ModelError(
            f"no valid choices were supplied for {name}",
            stage=stage,
            field=name,
        )
    if value not in allowed:
        raise ModelError(
            f"{name} must be one of {allowed}, got {value!r}",
            stage=stage,
            field=name,
            value=value,
        )
    return value


def require_mapping(value: object, *, name: str, stage: str,
                    allow_empty: bool = False) -> AbcMapping:
    """Return ``value`` as a non-string mapping whose keys are strings."""
    if not isinstance(value, AbcMapping):
        raise ModelError(
            f"{name} must be a mapping, got {type(value).__name__}",
            stage=stage,
            field=name,
            value=type(value).__name__,
        )
    if not allow_empty and not value:
        raise ModelError(
            f"{name} must be a non-empty mapping",
            stage=stage,
            field=name,
            value=0,
        )
    for key in value:
        if not isinstance(key, str) or not key.strip():
            raise ModelError(
                f"{name} keys must be non-empty strings, got {key!r}",
                stage=stage,
                field=name,
                value=key,
            )
    return value


def collect_problems(checks: Iterable[Callable[[], None]], *, stage: str,
                     field: str) -> None:
    """Run independent check callables and raise one aggregated ``ModelError``.

    Each check is expected to raise :class:`ModelError` on failure. All checks
    are run so a caller sees every contract violation in one pass instead of
    fixing them one at a time; a single failure still raises its original
    error so field/shape details stay precise.
    """
    problems = []
    for check in checks:
        try:
            check()
        except ModelError as exc:
            detail = exc.message
            if exc.field and exc.field not in detail:
                detail = f"{exc.field}: {detail}"
            problems.append(detail)
    if len(problems) == 1:
        raise ModelError(problems[0], stage=stage, field=field)
    if len(problems) > 1:
        raise ModelError.from_problems(
            problems, header=f"invalid {stage} {field}", stage=stage, field=field
        )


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
    min_elements: int = 0,
) -> torch.Tensor:
    """Return ``value`` as a tensor with the requested rank and shape.

    ``shape`` entries set to ``None`` are wildcards. With ``min_batch > 0``
    the tensor must carry a non-empty leading batch dimension, so an empty
    batch is rejected before any reduction divides or averages over it. With
    ``min_elements > 0`` the tensor must also contain at least that many
    entries in total.
    """
    tensor = require_tensor(value, name=name, stage=stage)
    if min_batch < 0 or min_elements < 0:
        raise ModelError(
            "min_batch and min_elements must be non-negative",
            stage=stage,
            field=name,
            value=(min_batch, min_elements),
        )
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
    if min_elements > 0 and tensor.numel() < min_elements:
        raise ModelError(
            f"{name} must have at least {min_elements} element(s), "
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


def require_dtype(
    value: object,
    *,
    name: str,
    stage: str,
    dtype: object = None,
    floating: bool = False,
) -> torch.Tensor:
    """Return ``value`` after checking its dtype.

    ``floating=True`` rejects integer, boolean and complex tensors; ``dtype``
    accepts either one :class:`torch.dtype` or a sequence of allowed dtypes.
    The check runs before any arithmetic so a mixed-precision handoff fails
    with a named :class:`ModelError` instead of a runtime broadcast error.
    """
    tensor = require_tensor(value, name=name, stage=stage)
    if floating and not tensor.is_floating_point():
        raise ModelError(
            f"{name} must be a floating-point tensor, got dtype {tensor.dtype}",
            stage=stage,
            field=name,
            value=str(tensor.dtype),
        )
    if dtype is not None:
        if isinstance(dtype, torch.dtype):
            allowed = (dtype,)
        elif isinstance(dtype, str):
            resolved = getattr(torch, dtype, None)
            if not isinstance(resolved, torch.dtype):
                raise ModelError(
                    f"dtype must be a torch.dtype or its name, got {dtype!r}",
                    stage=stage,
                    field=name,
                    value=dtype,
                )
            allowed = (resolved,)
        else:
            allowed = tuple(dtype)
        if tensor.dtype not in allowed:
            expected = " or ".join(str(item) for item in allowed)
            raise ModelError(
                f"{name} must have dtype {expected}, got {tensor.dtype}",
                stage=stage,
                field=name,
                value=str(tensor.dtype),
            )
    return tensor


def require_floating(value: object, *, name: str, stage: str) -> torch.Tensor:
    """Return ``value`` if it is a floating-point tensor."""
    return require_dtype(value, name=name, stage=stage, floating=True)


def require_device(
    value: object,
    *,
    name: str,
    stage: str,
    device: object = None,
) -> torch.Tensor:
    """Return ``value`` after checking it lives on ``device``.

    When ``device`` is omitted the tensor is only checked to be a tensor.
    Passing a model parameter's device catches a CPU batch handed to a GPU
    model (and vice versa) before the first matrix multiplication.
    """
    tensor = require_tensor(value, name=name, stage=stage)
    if device is not None:
        expected = torch.device(device)
        if tensor.device != expected:
            raise ModelError(
                f"{name} must be on device {expected}, got {tensor.device}",
                stage=stage,
                field=name,
                value=str(tensor.device),
            )
    return tensor


def require_same_dtype(
    a: object,
    aname: str,
    b: object,
    bname: str,
    *,
    stage: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``a, b`` after checking that both tensors share one dtype."""
    left = require_tensor(a, name=aname, stage=stage)
    right = require_tensor(b, name=bname, stage=stage)
    if left.dtype != right.dtype:
        raise ModelError(
            f"{bname} must have dtype {left.dtype} to match {aname}, "
            f"got {right.dtype}",
            stage=stage,
            field=bname,
            value=str(right.dtype),
        )
    return left, right


def require_same_device(
    a: object,
    aname: str,
    b: object,
    bname: str,
    *,
    stage: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``a, b`` after checking that both tensors live on one device."""
    left = require_tensor(a, name=aname, stage=stage)
    right = require_tensor(b, name=bname, stage=stage)
    if left.device != right.device:
        raise ModelError(
            f"{bname} must be on device {left.device} to match {aname}, "
            f"got {right.device}",
            stage=stage,
            field=bname,
            value=str(right.device),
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
    if tensor.is_meta:
        raise ModelError(
            f"{name} is on the meta device and carries no values",
            stage=stage,
            field=name,
            value=str(tensor.device),
        )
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
    """Return a floating loss tensor, raising when any entry is NaN or infinite."""
    tensor = require_floating(value, name=name, stage=stage)
    if tensor.is_meta:
        raise ModelError(
            f"{name} is on the meta device and carries no loss value",
            stage=stage,
            field=name,
            value=str(tensor.device),
        )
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
