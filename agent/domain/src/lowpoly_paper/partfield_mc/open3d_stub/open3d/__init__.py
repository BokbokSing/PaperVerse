"""Fail-closed import shim for PartField's unused point-cloud export path.

The supported Product tool always clusters triangle-mesh faces and therefore
does not call these namespaces. Keeping explicit sentinels makes an accidental
point-cloud invocation fail instead of silently producing false evidence.
"""


class _UnsupportedOpen3D:
    def __getattr__(self, name: str):
        raise RuntimeError(
            "PartField point-cloud export requires Open3D, which is unavailable "
            "for the DGX ARM64 Python 3.12 runtime; mesh clustering is supported"
        )


geometry = _UnsupportedOpen3D()
utility = _UnsupportedOpen3D()
io = _UnsupportedOpen3D()
