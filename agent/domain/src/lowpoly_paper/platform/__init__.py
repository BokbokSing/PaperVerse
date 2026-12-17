"""Portable domain-tool facade for Mac and DGX execution."""

from .config import PlatformSettings
from .service import ToolService

__all__ = ["PlatformSettings", "ToolService"]
