# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini (KRAFTON): RDA (Kimi Delta Attention + write gate) / NoPE MLA
hybrid on a 4-stream mHC residual with an MXFP8 SiTU-GLU MoE.

Only the ROCm implementation exists (`amd/`); the config and the
quantization config are shared.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .amd.model import Raon1MiniForCausalLM
    from .config import Raon1MiniConfig
    from .quant_config import Raon1MiniQuantConfig

_MODULES = {
    "Raon1MiniForCausalLM": ".amd.model",
    "Raon1MiniConfig": ".config",
    "Raon1MiniQuantConfig": ".quant_config",
}

__all__ = ["Raon1MiniConfig", "Raon1MiniForCausalLM", "Raon1MiniQuantConfig"]


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_MODULES[name], __name__), name)
