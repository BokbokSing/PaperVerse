"""Narrow compatibility hooks for the pinned official PartField scripts."""

import matplotlib
import matplotlib.cm as cm


if not hasattr(cm, "get_cmap"):
    def _get_cmap(name=None, lut=None):
        cmap = matplotlib.colormaps.get_cmap(name)
        return cmap.resampled(lut) if lut is not None else cmap

    cm.get_cmap = _get_cmap
