#!/usr/bin/env python3
"""Benchmark rle.py on compressible and incompressible data.

Usage: python3 benchmark.py [size_mb]
"""

import random
import sys
import time

from rle import decode, encode


def bench(name: str, data: bytes, rounds: int = 3) -> None:
    best_encode = min(_time(lambda: encode(data)) for _ in range(rounds))
    blob = encode(data)
    best_decode = min(_time(lambda: decode(blob)) for _ in range(rounds))
    assert decode(blob) == data
    mib = len(data) / (1024 * 1024)
    print(
        f"{name:<28} {len(data):>10,} B -> {len(blob):>10,} B "
        f"({len(blob) / len(data):6.2%})  "
        f"encode {mib / best_encode:7.1f} MiB/s  "
        f"decode {mib / best_decode:7.1f} MiB/s"
    )


def _time(func) -> float:
    start = time.perf_counter()
    func()
    return time.perf_counter() - start


def main() -> None:
    size_mb = float(sys.argv[1]) if len(sys.argv) > 1 else 4
    size = int(size_mb * 1024 * 1024)
    rng = random.Random(2026)

    # Long runs: the best case for RLE.
    runs = b"".join(
        bytes([rng.randrange(256)]) * rng.randrange(50, 5000)
        for _ in range(size // 2500)
    )
    # Text-like: words separated by spaces, occasional repeated letters.
    words = [b"the", b"quick", b"brown", b"fox", b"jumps", b"over",
             b"lazy", b"dog", b"hello", b"world", b"data", b"stream"]
    text = b" ".join(rng.choice(words) for _ in range(size // 6))
    # Random bytes: incompressible, worst case.
    noise = bytes(rng.getrandbits(8) for _ in range(size))
    # Sparse binary: mostly zeros with scattered values (like a bitmap).
    sparse = bytearray(size)
    for _ in range(size // 100):
        sparse[rng.randrange(size)] = rng.randrange(1, 256)

    bench("long runs", runs)
    bench("text-like", text)
    bench("sparse binary (99% zeros)", bytes(sparse))
    bench("random (incompressible)", noise)


if __name__ == "__main__":
    main()
