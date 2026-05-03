from __future__ import annotations

from collections.abc import Callable

from simple_trace.tracer import Tracer


def is_available() -> bool: ...


def python_abi_tag() -> str: ...


def install_eval_frame(tracer: Tracer) -> None: ...


def remove_eval_frame() -> None: ...
