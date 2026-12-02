"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # Use the full parcel_id (depot-route-sequence) so keys distribute evenly across workers.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Use a deterministic hash (blake2b) so all spawned worker processes agree on shard assignment.
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n
