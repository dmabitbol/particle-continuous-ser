"""Frame intervals use Python's convention: start inclusive, end exclusive."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    keep_start: int
    keep_end: int


def windows(length, size=600, overlap=50, tail="keep"):
    """Split one part. Keep boundaries are absolute indices for reconstruction."""
    if length <= 0 or tail not in {"keep", "shift", "drop"}:
        raise ValueError("Expected positive length and tail='keep', 'shift' or 'drop'")
    if size is None:
        return [Window(0, length, 0, length)]
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < window size")

    spans = []
    start = 0
    while True:
        end = min(start + size, length)
        if end - start < size:
            if tail == "drop":
                break
            if tail == "shift":
                start = max(0, length - size)
        spans.append((start, end))
        # Stop once the last frame is covered, even if another stride would fit.
        if end == length:
            break
        start += size - overlap

    # Use actual overlaps because shifting the last window changes its overlap.
    cuts = [(left[1] + right[0]) // 2 for left, right in zip(spans, spans[1:])]
    return [
        Window(a, b, cuts[i - 1] if i else a, cuts[i] if i < len(cuts) else b)
        for i, (a, b) in enumerate(spans)
    ]
