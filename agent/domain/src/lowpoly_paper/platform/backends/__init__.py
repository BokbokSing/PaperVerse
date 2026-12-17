from .base import BackendResult, ExecutionRequest
from .dgx_http import DgxHttpBackend

try:
    from .local_mac import LocalMacBackend
except ModuleNotFoundError as exc:
    if not str(exc.name or "").endswith("local_mac"):
        raise
    LocalMacBackend = None  # type: ignore[assignment]

__all__ = ["BackendResult", "ExecutionRequest", "DgxHttpBackend", "LocalMacBackend"]
