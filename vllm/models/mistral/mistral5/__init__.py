# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .nvidia.model import (
        Mistral5ForCausalLM,
        Mistral5ForConditionalGeneration,
    )
    from .nvidia.mtp import Mistral5MTP

__all__ = [
    "Mistral5ForCausalLM",
    "Mistral5ForConditionalGeneration",
    "Mistral5MTP",
]


def _implementation_module(module: str) -> Any:
    impl = "amd" if current_platform.is_rocm() else "nvidia"
    return import_module(f".{impl}.{module}", __name__)


def configure_checkpoint(vllm_config: "VllmConfig") -> None:
    if current_platform.is_rocm():
        from .amd import verify_device

        verify_device()
        _implementation_module("fp8_scales").exclude_ml5_modules_without_fp8_scales(
            vllm_config
        )


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = "mtp" if name == "Mistral5MTP" else "model"
        return getattr(_implementation_module(module), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
