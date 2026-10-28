"""Product folder of a reduced group (``romanxyz make-products``; run at the end of ``romanxyz reduce``).

:mod:`.build` assembles it; :mod:`.mosaic`, :mod:`.vi`, :mod:`.emitters`, :mod:`.science` and :mod:`.quality`
make its parts and are usable on their own.
"""

from .build import PRODUCT_VERSION, make_products  # noqa: F401
