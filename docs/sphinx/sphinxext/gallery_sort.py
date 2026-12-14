"""Custom Sphinx-Gallery sorting keys for the pvlib example gallery."""

import os

from sphinx_gallery.sorting import NumberOfCodeLinesSortKey

# Explicit ordering for specific example gallery subsections.
# Subsections and examples not listed here fall back to
# sphinx-gallery's default NumberOfCodeLinesSortKey.
GALLERY_SUBSECTION_ORDER = {
    'irradiance-transposition': [
        'plot_ghi_transposition.py',
        'plot_transposition_gain.py',
        'plot_interval_transposition_error.py',
        'use_perez_modelchain.py',
        'plot_mixed_orientation.py',
        'plot_seasonal_tilt.py',
        'plot_rtranpose_year.py',
        'plot_rtranpose_limitations.py',
    ],
}


class CustomGallerySortKey(NumberOfCodeLinesSortKey):
    """Sort gallery examples using explicit per-subsection order when defined.

    Examples in subsections listed in :data:`GALLERY_SUBSECTION_ORDER` appear
    in the specified order. Any unlisted examples in those subsections, as well
    as all examples in other subsections, fall back to
    :class:`sphinx_gallery.sorting.NumberOfCodeLinesSortKey`.
    """

    def __call__(self, filename):
        subsection = os.path.basename(os.path.normpath(str(self.src_dir)))
        order = GALLERY_SUBSECTION_ORDER.get(subsection)
        if order is not None:
            name = os.path.basename(str(filename))
            if name in order:
                return (0, order.index(name))
        return (1, super().__call__(filename))
