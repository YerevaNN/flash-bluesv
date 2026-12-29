# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""flash-bluesv: IO-aware sub-cube Tensor Core megakernel accelerator for BlueQubit's bluesv."""

from flash_bluesv.runner import FlashCirqRunner

CirqRunner = FlashCirqRunner
__version__ = "0.1.0"

__all__ = ["FlashCirqRunner", "CirqRunner", "__version__"]
