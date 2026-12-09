"""deja: a safe, plug-and-play cache for slow, repeated calls."""

from deja.cache import MISS, Cache, default_is_negative, fingerprint
from deja.normalize import normalize

__all__ = ["MISS", "Cache", "default_is_negative", "fingerprint", "normalize"]
__version__ = "0.1.0"
