# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Precision metadata of Raon-1-mini checkpoints.

The release declares ``quant_method: mxfp8``, but only the routed experts are
MXFP8 (e4m3 weights, e8m0 ``weight_scale_inv`` per 32 columns); they are
handled by ``Raon1MiniMoE`` itself. Every other layer runs unquantized, so
this config claims the checkpoint before vLLM's generic MXFP8 config would
and quantizes nothing.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.models.raon1_mini.config import RAON1_MINI_ARCHITECTURES


class Raon1MiniQuantConfig(QuantizationConfig):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        method = config.get("quant_method")
        if method not in (None, "mxfp8"):
            raise ValueError(f"Unsupported Raon-1-mini quant_method: {method}")
        block = config.get("weight_block_size", [1, 32])
        if list(block) != [1, 32]:
            raise ValueError(
                f"Raon-1-mini MXFP8 needs weight_block_size [1, 32], got {block}"
            )
        if config.get("dequantize"):
            raise ValueError(
                "Raon-1-mini: dequantize=true checkpoints are not supported"
            )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "raon1_mini"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Raon1MiniQuantConfig:
        return cls(config)

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> QuantizationMethods | None:
        architectures = getattr(hf_config, "architectures", None) or []
        if RAON1_MINI_ARCHITECTURES & set(architectures):
            return "raon1_mini"
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        return None
