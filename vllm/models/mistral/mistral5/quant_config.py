# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral 5."""

from fnmatch import fnmatch
from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import build_linear_method
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.platforms import current_platform


class Mistral5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Linears that checkpoints never quantize are built without a quant config.
    """

    def __init__(
        self,
        mxfp8_linears: bool,
        mxfp4_dense_modules: list[str] | frozenset[str] = (),
        exclude_modules: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears
        self.mxfp4_dense_modules: frozenset[str] = frozenset(
            m.removeprefix("language_model.") for m in mxfp4_dense_modules
        )
        self.exclude_modules: list[str] = list(exclude_modules or ())

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral5"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0 if current_platform.is_rocm() else 90

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Mistral5QuantConfig":
        return cls(
            config["mxfp8_linears"],
            mxfp4_dense_modules=config.get("mxfp4_dense_modules") or (),
            exclude_modules=config.get("exclude_modules"),
        )

    def _is_excluded(self, prefix: str) -> bool:
        norm_prefix = prefix.removeprefix("language_model.")
        return any(
            fnmatch(prefix, pat) or fnmatch(norm_prefix, pat)
            for pat in self.exclude_modules
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if current_platform.is_rocm():
            from .amd.mxfp4_routed_experts import (
                MistralMxfp4DenseLinearMethod,
                MistralMxfp4Mxfp8BF16MoEMethod,
            )

            if isinstance(layer, LinearBase) and self.mxfp4_dense_modules:
                norm_prefix = prefix.removeprefix("language_model.")
                if (
                    norm_prefix in self.mxfp4_dense_modules
                    or prefix in self.mxfp4_dense_modules
                ):
                    return MistralMxfp4DenseLinearMethod()
            if isinstance(layer, LinearBase) and self.exclude_modules:
                if self._is_excluded(prefix):
                    return UnquantizedLinearMethod()
            if isinstance(layer, RoutedExperts):
                return MistralMxfp4Mxfp8BF16MoEMethod(
                    moe=layer.moe_config, packed=True
                )
        if isinstance(layer, RoutedExperts):
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears:
                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None
