"""macOS / Apple Silicon (MPS) compatibility layer for FlowHMR.

All macOS-specific runtime adaptations live inside this package so upstream
repository files and third-party submodules remain clean and easy to maintain.
"""

from .mps_patch import default_device, enable_mps_support, is_mps_available

__all__ = ["default_device", "enable_mps_support", "is_mps_available"]
