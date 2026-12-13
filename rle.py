#!/usr/bin/env python3
"""Run-length encoding for bytes and text — pure Python, standard library only.

The encoded form is a headerless stream of packets.  Each packet starts
with one control byte ``C``:

==============  ============================================================
``0x00..0x7F``  Literal packet: the next ``C + 1`` bytes (1..128) are
                copied verbatim.
``0x80..0xFE``  Short run: the next byte is repeated ``C - 0x80 + 3``
                times (3..129).
``0xFF``        Long run: the next two bytes are a big-endian count
                ``N`` (1..65535); the byte after them is repeated
                ``N`` times.
==============  ============================================================

Design notes:

* A run packet costs 2 bytes, so runs shorter than 3 are never encoded
  as runs — they ride along inside literal packets instead.
* Incompressible data grows by at most 1 byte per 128 input bytes
  (about 0.8%), because literal packets carry 128 bytes per control
  byte.
* Empty input encodes to empty output; there is no header or trailer,
  so encoded streams can be concatenated only if each piece was
  flushed on a packet boundary (the streaming encoder guarantees this
  for its own output).
* Decoding is strict: a truncated packet raises :class:`ValueError`
  instead of silently returning partial data.

Library use::

    from rle import encode, decode, encode_text, decode_text

    blob = encode(b"aaaaaaaaaabbb")      # 5 bytes
    assert decode(blob) == b"aaaaaaaaaabbb"
    assert decode_text(encode_text("héllo")) == "héllo"

Streaming use (constant memory, arbitrary chunk boundaries)::

    from rle import Encoder, Decoder

    enc = Encoder()
    out = enc.feed(chunk1) + enc.feed(chunk2) + enc.finish()

    dec = Decoder()
    raw = dec.feed(out_piece) + dec.finish()   # finish() validates

CLI::

    python3 rle.py encode input.bin -o input.rle
    python3 rle.py decode input.rle -o input.bin
    cat input.bin | python3 rle.py encode > input.rle
    python3 rle.py encode --stats input.bin > input.rle   # stats to stderr
"""

from __future__ import annotations

import argparse
import re
import sys

__all__ = [
    "encode",
    "decode",
    "encode_text",
    "decode_text",
    "Encoder",
    "Decoder",
]

# A run worth encoding: the same byte at least 3 times in a row.
# The regex engine does the scanning in C, which is what makes the
# pure-Python encoder fast enough to be useful.
_RUN_RE = re.compile(rb"(.)\1{2,}", re.DOTALL)

_MAX_LITERAL = 128        # bytes per literal packet
_MAX_SHORT_RUN = 129      # repeats per short-run packet
_MAX_LONG_RUN = 0xFFFF    # repeats per long-run packet
# While streaming, an unfinished trailing run is held back because the
# next chunk may extend it.  Once it is this long we flush most of it
# anyway so memory stays bounded on pathological inputs (e.g. a 1 GB
# file of one repeated byte fed in small chunks).
_STREAM_RUN_FLUSH = 1 << 20


def _emit_literals(out: bytearray, data: bytes) -> None:
    """Append ``data`` to ``out`` as one or more literal packets."""
    for start in range(0, len(data), _MAX_LITERAL):
        chunk = data[start:start + _MAX_LITERAL]
        out.append(len(chunk) - 1)
        out += chunk


def _emit_run(out: bytearray, byte: int, count: int) -> None:
    """Append a run of ``count`` copies of ``byte`` to ``out``.

    ``count`` must be at least 3 (shorter runs belong in literals),
    except that a remainder of 1 or 2 left over after splitting a
    very long run is emitted as a literal packet.
    """
    while count > _MAX_LONG_RUN:
        out.append(0xFF)
        out += _MAX_LONG_RUN.to_bytes(2, "big")
        out.append(byte)
        count -= _MAX_LONG_RUN
    if count >= _MAX_SHORT_RUN + 1:
        out.append(0xFF)
        out += count.to_bytes(2, "big")
        out.append(byte)
    elif count >= 3:
        out.append(0x80 + count - 3)
        out.append(byte)
    elif count:
        _emit_literals(out, bytes([byte]) * count)


def encode(data: bytes) -> bytes:
    """Encode ``data`` and return the packet stream as ``bytes``."""
    if not data:
        return b""
    out = bytearray()
    pos = 0
    for match in _RUN_RE.finditer(data):
        start, end = match.span()
        if start > pos:
            _emit_literals(out, data[pos:start])
        _emit_run(out, data[start], end - start)
        pos = end
    if pos < len(data):
        _emit_literals(out, data[pos:])
    return bytes(out)


def decode(data: bytes) -> bytes:
    """Decode a packet stream produced by :func:`encode`.

    Raises :class:`ValueError` if the stream ends mid-packet.
    """
    out = bytearray()
    pos = 0
    end = len(data)
    while pos < end:
        control = data[pos]
        pos += 1
        if control < 0x80:
            count = control + 1
            if pos + count > end:
                raise ValueError(
                    f"truncated literal packet at offset {pos - 1}: "
                    f"want {count} bytes, have {end - pos}"
                )
            out += data[pos:pos + count]
            pos += count
        elif control < 0xFF:
            if pos >= end:
                raise ValueError(
                    f"truncated run packet at offset {pos - 1}: missing byte"
                )
            out += bytes([data[pos]]) * (control - 0x80 + 3)
            pos += 1
        else:
            if pos + 3 > end:
                raise ValueError(
                    f"truncated long-run packet at offset {pos - 1}: "
                    f"want 3 bytes, have {end - pos}"
                )
            count = int.from_bytes(data[pos:pos + 2], "big")
            out += bytes([data[pos + 2]]) * count
            pos += 3
    return bytes(out)


def encode_text(text: str, encoding: str = "utf-8") -> bytes:
    """Encode a string (UTF-8 by default) to a packet stream."""
    return encode(text.encode(encoding))


def decode_text(data: bytes, encoding: str = "utf-8") -> str:
    """Decode a packet stream back to a string."""
    return decode(data).decode(encoding)


class Encoder:
    """Streaming encoder: feed chunks, get encoded pieces back.

    Memory use is bounded regardless of input size: only the current
    unfinished trailing run (capped, see ``_STREAM_RUN_FLUSH``) plus
    the chunk being processed are held.
    """

    def __init__(self) -> None:
        self._pending = bytearray()   # unsettled tail of the input
        self._finished = False

    def feed(self, chunk: bytes) -> bytes:
        """Encode ``chunk``; returns whatever output is settled."""
        if self._finished:
            raise ValueError("feed() after finish()")
        if not chunk:
            return b""
        self._pending += chunk
        return self._drain(final=False)

    def finish(self) -> bytes:
        """Flush the remaining tail.  Call once, at end of input."""
        if self._finished:
            return b""
        self._finished = True
        return self._drain(final=True)

    def _drain(self, final: bool) -> bytes:
        data = bytes(self._pending)
        if final:
            self._pending.clear()
            return encode(data)
        if not data:
            return b""
        # The trailing run of identical bytes is unsettled: the next
        # chunk might extend it into (or lengthen) a run.  Everything
        # before it is settled and can be encoded now.
        last = data[-1]
        tail_start = len(data)
        while tail_start > 0 and data[tail_start - 1] == last:
            tail_start -= 1
        tail_len = len(data) - tail_start
        out = bytearray()
        if tail_len > _STREAM_RUN_FLUSH:
            # Pathologically long single run: flush all but a small
            # remainder so the pending buffer cannot grow without
            # bound.  The flushed part is a whole number of long-run
            # packets, so the stream stays valid.
            flush = tail_len - (tail_len % _MAX_LONG_RUN)
            if flush == tail_len:      # keep a remainder pending
                flush -= _MAX_LONG_RUN
            out += encode(data[:tail_start])
            _emit_run(out, last, flush)
            del self._pending[:tail_start + flush]
            return bytes(out)
        settled = data[:tail_start]
        del self._pending[:tail_start]
        return encode(settled)


class Decoder:
    """Streaming decoder: feed encoded pieces, get raw bytes back.

    Packets split across chunk boundaries are buffered.  Call
    :meth:`finish` at end of input to verify nothing was truncated.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._finished = False

    def feed(self, chunk: bytes) -> bytes:
        """Decode ``chunk``; returns all complete packets' output."""
        if self._finished:
            raise ValueError("feed() after finish()")
        self._buffer += chunk
        out = bytearray()
        pos = 0
        buf = self._buffer
        while pos < len(buf):
            control = buf[pos]
            if control < 0x80:
                count = control + 1
                if pos + 1 + count > len(buf):
                    break            # wait for the rest of the packet
                out += buf[pos + 1:pos + 1 + count]
                pos += 1 + count
            elif control < 0xFF:
                if pos + 2 > len(buf):
                    break
                out += bytes([buf[pos + 1]]) * (control - 0x80 + 3)
                pos += 2
            else:
                if pos + 4 > len(buf):
                    break
                count = int.from_bytes(buf[pos + 1:pos + 3], "big")
                out += bytes([buf[pos + 3]]) * count
                pos += 4
        del buf[:pos]
        return bytes(out)

    def finish(self) -> bytes:
        """Validate the stream ended on a packet boundary."""
        self._finished = True
        if self._buffer:
            raise ValueError(
                f"truncated stream: {len(self._buffer)} leftover "
                f"byte(s) form an incomplete packet"
            )
        return b""


def _read_all(path: str | None) -> bytes:
    if path is None or path == "-":
        return sys.stdin.buffer.read()
    with open(path, "rb") as handle:
        return handle.read()


def _write_all(path: str | None, data: bytes) -> None:
    if path is None or path == "-":
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    else:
        with open(path, "wb") as handle:
            handle.write(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rle.py",
        description="Run-length encode or decode a file or stdin.",
    )
    parser.add_argument("command", choices=["encode", "decode"])
    parser.add_argument(
        "input", nargs="?", default="-",
        help="input file (default: stdin)",
    )
    parser.add_argument(
        "-o", "--output", default="-",
        help="output file (default: stdout)",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="print input/output sizes and ratio to stderr",
    )
    args = parser.parse_args(argv)

    data = _read_all(args.input)
    try:
        result = encode(data) if args.command == "encode" else decode(data)
    except ValueError as exc:
        print(f"rle.py: {exc}", file=sys.stderr)
        return 1
    _write_all(args.output, result)
    if args.stats:
        ratio = (len(result) / len(data)) if data else 0.0
        print(
            f"{args.command}: {len(data)} -> {len(result)} bytes "
            f"({ratio:.1%} of input)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
