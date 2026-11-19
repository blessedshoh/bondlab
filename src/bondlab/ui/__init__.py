"""Optional, stdlib-only calculator front end.

Imports from :mod:`bondlab`; the core never imports from here. It is a transport and a
renderer -- it computes nothing (see :mod:`bondlab.ui.service`).
"""

from bondlab.ui.server import serve

__all__ = ["serve"]
