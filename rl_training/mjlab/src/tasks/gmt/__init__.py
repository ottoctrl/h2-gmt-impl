"""Our G1/H2 general motion tracker (not a TWIST / BeyondMimic clone)."""

# The generic package importer does not descend through the otherwise empty
# ``config`` namespace, so register H2 tasks explicitly for train.py/tyro.
from .config import h2 as _h2  # noqa: F401
