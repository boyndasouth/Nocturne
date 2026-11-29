"""Nocturne client: use Nocturne as your agent's long-term memory.

Before answering, `recall` the memories relevant to the user's message and put them in
your prompt; after answering, `remember` the exchange. Nocturne's sleep cycle turns the
conversation into facts while you're idle: duplicates merged, outdated facts superseded
(with their history kept), related ideas linked.
"""

from nocturne_client.client import AsyncNocturne, Nocturne, NocturneError, NotFound, RateLimited
from nocturne_client.types import EndUser, Memory, Recall, Remembered, Role, Turn

__all__ = [
    "AsyncNocturne",
    "EndUser",
    "Memory",
    "NotFound",
    "Nocturne",
    "NocturneError",
    "RateLimited",
    "Recall",
    "Remembered",
    "Role",
    "Turn",
]
__version__ = "0.1.0"
