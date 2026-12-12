"""deja: a safe, plug-and-play cache for slow, repeated calls."""

from deja.cache import MISS, Cache, default_is_negative, fingerprint
from deja.guards import DEFAULT_GUARDS, negation_guard, number_guard, word_order_guard
from deja.normalize import normalize
from deja.semantic import Semantic

__all__ = ["DEFAULT_GUARDS", "MISS", "Cache", "Semantic", "default_is_negative", "fingerprint",
           "negation_guard", "normalize", "number_guard",
           "word_order_guard"]
__version__ = "0.3.0"
