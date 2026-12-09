import time
import pytest
from agent.key_pool import KeyPool


def test_rotates_round_robin():
    pool = KeyPool(["key1", "key2", "key3"])
    seen = [pool.get() for _ in range(6)]
    assert seen == ["key1", "key2", "key3", "key1", "key2", "key3"]


def test_single_key_always_returned():
    pool = KeyPool(["only-key"])
    assert pool.get() == "only-key"
    assert pool.get() == "only-key"


def test_rejects_empty_key_list():
    with pytest.raises(ValueError):
        KeyPool([])


def test_rate_limited_key_skipped_until_cooldown_expires():
    pool = KeyPool(["key1", "key2"])
    pool.mark_rate_limited("key1", retry_after=0.2)

    # key1 is on cooldown — only key2 should come back
    for _ in range(3):
        assert pool.get() == "key2"

    time.sleep(0.25)
    # cooldown expired — key1 is eligible again
    seen = {pool.get() for _ in range(4)}
    assert "key1" in seen


def test_status_reports_active_count():
    pool = KeyPool(["key1", "key2"])
    assert pool.status() == "2/2 keys active"
    pool.mark_rate_limited("key1", retry_after=5)
    assert pool.status() == "1/2 keys active"
