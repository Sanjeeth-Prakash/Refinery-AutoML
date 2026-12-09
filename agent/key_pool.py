"""
Key pool for rotating across multiple API keys.
More keys = more throughput. If one hits rate limit it goes on cooldown
and the next key is used automatically.
"""
import time
import threading


class KeyPool:
    def __init__(self, keys: list[str]):
        if not keys:
            raise ValueError("KeyPool requires at least one API key.")
        self.keys = keys
        self._index = 0
        self._cooldowns: dict[str, float] = {}  # key -> epoch when usable again
        self._lock = threading.Lock()

    def get(self) -> str:
        """Return the next available key, waiting if all are on cooldown."""
        with self._lock:
            now = time.time()
            # Try each key in round-robin order
            for _ in range(len(self.keys)):
                key = self.keys[self._index % len(self.keys)]
                self._index = (self._index + 1) % len(self.keys)
                if self._cooldowns.get(key, 0) <= now:
                    return key

            # All keys on cooldown — wait for the soonest one to recover
            earliest = min(self._cooldowns.values())
            wait = max(0, earliest - now)

        print(f"[KEY POOL] All {len(self.keys)} keys on cooldown. Waiting {wait:.1f}s...")
        time.sleep(wait + 0.5)
        return self.get()  # recurse once cooldown lifted

    def mark_rate_limited(self, key: str, retry_after: float = 60.0):
        """Put a key on cooldown after a 429."""
        with self._lock:
            self._cooldowns[key] = time.time() + retry_after
        print(f"[KEY POOL] Key ...{key[-6:]} rate-limited. Cooldown {retry_after:.0f}s. "
              f"Active keys: {self._active_count()}/{len(self.keys)}")

    def _active_count(self) -> int:
        now = time.time()
        return sum(1 for k in self.keys if self._cooldowns.get(k, 0) <= now)

    def status(self) -> str:
        now = time.time()
        active = self._active_count()
        return f"{active}/{len(self.keys)} keys active"
