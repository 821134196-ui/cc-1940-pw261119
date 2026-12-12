import threading
import time

import pytest

from pnp_api.cache import LRUCache


def test_put_and_get():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1
    assert c.get("b") == 2
    assert c.get("missing") is None


def test_lru_eviction_order():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1  # touch a, so b is now oldest
    c.put("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 1
    assert c.get("c") == 3
    assert c.evictions == 1


def test_update_existing_does_not_grow():
    c = LRUCache(1)
    c.put("a", 1)
    c.put("a", 2)
    assert len(c) == 1
    assert c.get("a") == 2


def test_get_or_load():
    c = LRUCache(4)
    calls = []

    def loader():
        calls.append(1)
        return "v"

    assert c.get_or_load("k", loader) == "v"
    assert c.get_or_load("k", loader) == "v"
    assert len(calls) == 1


def test_stats_counters():
    c = LRUCache(2)
    c.put("a", 1)
    c.get("a")
    c.get("nope")
    s = c.stats()
    assert s["hits"] == 1
    assert s["misses"] == 1
    assert s["hit_rate"] == pytest.approx(0.5)
    assert s["size"] == 1


def test_thread_safety_smoke():
    c = LRUCache(32)

    def worker(base):
        for k in range(200):
            c.put(f"{base}-{k}", k)
            c.get(f"{base}-{k}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(c) <= 32


def test_capacity_validation():
    with pytest.raises(ValueError):
        LRUCache(0)
