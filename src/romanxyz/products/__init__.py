"""Product folder of a reduced group (``romanxyz make-products``; run at the end of ``romanxyz reduce``).

:mod:`.build` assembles it from the robust emitters (:mod:`romanxyz.post.emitters`); :mod:`.mosaic`, :mod:`.vi`,
:mod:`.emitters` and :mod:`.ownership` make its parts and are usable on their own.
"""

from .build import PRODUCT_VERSION, make_products  # noqa: F401
