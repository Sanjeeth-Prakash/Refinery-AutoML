from config import COMPACTION_THRESHOLD


def estimate_tokens(history: list) -> int:
    """Rough token estimate: count all text characters / 4."""
    total = 0
    for content in history:
        for part in content.parts:
            if hasattr(part, "text") and part.text:
                total += len(part.text)
    return total // 4


def should_compact(history: list) -> bool:
    return estimate_tokens(history) > COMPACTION_THRESHOLD
