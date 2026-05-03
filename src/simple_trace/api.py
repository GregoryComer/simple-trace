from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from .config import TraceOptions
from .tracer import Tracer
from ._native import install_eval_frame, remove_eval_frame


@dataclass(frozen=True, slots=True)
class TracePackage:
    """Placeholder return type for the future stage-1 trace package."""


def trace(
    module: torch.nn.Module,
    args: Sequence[object] = (),
    kwargs: Mapping[str, object] | None = None,
    *,
    options: TraceOptions | None = None,
) -> TracePackage:
    tracer = Tracer()
    install_eval_frame(tracer)
    kwargs = kwargs or {}
    try:
        module(*args, **kwargs)
    finally:
        remove_eval_frame()

