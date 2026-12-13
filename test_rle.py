#!/usr/bin/env python3
"""Tests for rle.py — run with:  python3 -m unittest -v"""

import os
import random
import subprocess
import sys
import tempfile
import unittest

from rle import Decoder, Encoder, decode, decode_text, encode, encode_text

HERE = os.path.dirname(os.path.abspath(__file__))


def round_trip(data: bytes) -> bytes:
    return decode(encode(data))


class TestRoundTrip(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(encode(b""), b"")
        self.assertEqual(decode(b""), b"")
        self.assertEqual(round_trip(b""), b"")

    def test_single_byte(self):
        for value in (0, 1, 65, 127, 128, 255):
            data = bytes([value])
            self.assertEqual(round_trip(data), data)

    def test_two_same_bytes_stay_literal(self):
        # A run packet costs 2 bytes, so "aa" must not become a run.
        self.assertEqual(encode(b"aa"), b"\x01aa")
        self.assertEqual(round_trip(b"aa"), b"aa")

    def test_shortest_run(self):
        self.assertEqual(encode(b"aaa"), b"\x80a")
        self.assertEqual(round_trip(b"aaa"), b"aaa")

    def test_run_lengths_around_boundaries(self):
        for count in (3, 4, 127, 128, 129, 130, 131, 255, 256, 257,
                      1000, 65534, 65535, 65536, 65537, 131070, 200000):
            data = b"x" * count
            self.assertEqual(round_trip(data), data, f"count={count}")

    def test_long_run_uses_long_packet(self):
        # 1000 repeats: one 0xFF packet, 4 bytes total.
        encoded = encode(b"z" * 1000)
        self.assertEqual(encoded, b"\xff\x03\xe8z")

    def test_alternating_bytes(self):
        data = b"ab" * 5000
        self.assertEqual(round_trip(data), data)

    def test_all_256_byte_values(self):
        data = bytes(range(256))
        self.assertEqual(round_trip(data), data)
        repeated = data * 40
        self.assertEqual(round_trip(repeated), repeated)

    def test_runs_of_every_byte_value(self):
        data = b"".join(bytes([value]) * 300 for value in range(256))
        self.assertEqual(round_trip(data), data)

    def test_mixed_content(self):
        data = (b"hello     world" + b"\x00" * 500 + b"tail"
                + bytes(range(256)) + b"!" * 129 + b"end")
        self.assertEqual(round_trip(data), data)

    def test_literal_packet_boundary(self):
        # 128 incompressible bytes = one packet; 129 = two packets.
        data128 = bytes(range(128))
        self.assertEqual(len(encode(data128)), 129)
        data129 = bytes(range(129))
        self.assertEqual(len(encode(data129)), 131)
        self.assertEqual(round_trip(data129), data129)

    def test_incompressible_growth_bound(self):
        rng = random.Random(42)
        data = bytes(rng.getrandbits(8) for _ in range(100_000))
        encoded = encode(data)
        # At most one control byte per 128 literal bytes, plus slack
        # for the short runs random data occasionally contains.
        self.assertLessEqual(len(encoded), len(data) + len(data) // 128 + 16)
        self.assertEqual(decode(encoded), data)

    def test_random_round_trips(self):
        rng = random.Random(1234)
        for trial in range(200):
            length = rng.randrange(0, 3000)
            # Small alphabet -> plenty of runs of every length.
            alphabet = bytes(rng.sample(range(256), rng.choice([1, 2, 3, 8, 256])))
            data = bytes(rng.choice(alphabet) for _ in range(length))
            self.assertEqual(round_trip(data), data, f"trial={trial}")

    def test_structured_random_round_trips(self):
        rng = random.Random(99)
        for trial in range(100):
            parts = []
            for _ in range(rng.randrange(1, 40)):
                if rng.random() < 0.5:
                    parts.append(bytes([rng.randrange(256)])
                                 * rng.randrange(1, 70000))
                else:
                    parts.append(bytes(rng.getrandbits(8)
                                       for _ in range(rng.randrange(0, 300))))
            data = b"".join(parts)
            self.assertEqual(round_trip(data), data, f"trial={trial}")

    def test_compression_actually_compresses(self):
        data = b"a" * 100_000
        self.assertLess(len(encode(data)), 20)


class TestText(unittest.TestCase):
    def test_ascii(self):
        self.assertEqual(decode_text(encode_text("hello world")), "hello world")

    def test_unicode(self):
        text = "héllo wörld — ünïcödé ✓✓✓✓✓✓✓✓✓✓"
        self.assertEqual(decode_text(encode_text(text)), text)

    def test_empty_text(self):
        self.assertEqual(encode_text(""), b"")
        self.assertEqual(decode_text(b""), "")

    def test_other_encoding(self):
        blob = encode_text("café", encoding="latin-1")
        self.assertEqual(decode_text(blob, encoding="latin-1"), "café")


class TestStrictDecode(unittest.TestCase):
    def test_truncated_literal(self):
        with self.assertRaises(ValueError):
            decode(b"\x05ab")          # promises 6 bytes, gives 2

    def test_truncated_run(self):
        with self.assertRaises(ValueError):
            decode(b"\x80")            # run packet without its byte

    def test_truncated_long_run(self):
        with self.assertRaises(ValueError):
            decode(b"\xff\x01")        # long run missing count/byte
        with self.assertRaises(ValueError):
            decode(b"\xff\x01\x00")    # long run missing the byte

    def test_truncation_after_valid_packet(self):
        with self.assertRaises(ValueError):
            decode(encode(b"hello") + b"\x03x")


class TestStreaming(unittest.TestCase):
    def _stream_round_trip(self, data: bytes, chunk_sizes) -> bytes:
        enc = Encoder()
        pieces = []
        pos = 0
        index = 0
        while pos < len(data):
            size = chunk_sizes[index % len(chunk_sizes)]
            pieces.append(enc.feed(data[pos:pos + size]))
            pos += size
            index += 1
        pieces.append(enc.finish())
        blob = b"".join(pieces)

        dec = Decoder()
        out = []
        pos = 0
        index = 0
        while pos < len(blob):
            size = chunk_sizes[(index + 1) % len(chunk_sizes)]
            out.append(dec.feed(blob[pos:pos + size]))
            pos += size
            index += 1
        out.append(dec.finish())
        return b"".join(out)

    def test_byte_at_a_time(self):
        data = b"aaabbb" + bytes(range(256)) + b"z" * 5000 + b"tail"
        self.assertEqual(self._stream_round_trip(data, [1]), data)

    def test_odd_chunk_sizes(self):
        rng = random.Random(7)
        data = b"".join(bytes([rng.randrange(4)]) * rng.randrange(1, 400)
                        for _ in range(200))
        self.assertEqual(self._stream_round_trip(data, [1, 2, 3, 7, 64, 999]),
                         data)

    def test_run_split_across_chunks_merges(self):
        enc = Encoder()
        blob = enc.feed(b"aa") + enc.feed(b"aaa") + enc.feed(b"a") + enc.finish()
        self.assertEqual(decode(blob), b"a" * 6)
        # Merged into a single run packet, not three pieces.
        self.assertEqual(blob, b"\x83a")

    def test_literal_then_run_across_chunks(self):
        enc = Encoder()
        blob = enc.feed(b"xy") + enc.feed(b"y") + enc.feed(b"yy") + enc.finish()
        self.assertEqual(decode(blob), b"xyyyy")

    def test_empty_chunks(self):
        enc = Encoder()
        blob = enc.feed(b"") + enc.feed(b"abc") + enc.feed(b"") + enc.finish()
        self.assertEqual(decode(blob), b"abc")
        dec = Decoder()
        self.assertEqual(dec.feed(b"") + dec.feed(blob) + dec.finish(), b"abc")

    def test_finish_twice_and_feed_after_finish(self):
        enc = Encoder()
        enc.feed(b"data")
        enc.finish()
        self.assertEqual(enc.finish(), b"")
        with self.assertRaises(ValueError):
            enc.feed(b"more")
        dec = Decoder()
        dec.feed(encode(b"data"))
        dec.finish()
        with self.assertRaises(ValueError):
            dec.feed(b"more")

    def test_decoder_finish_detects_truncation(self):
        dec = Decoder()
        dec.feed(b"\x05ab")
        with self.assertRaises(ValueError):
            dec.finish()

    def test_streaming_matches_one_shot_content(self):
        # Streaming output need not be byte-identical to one-shot
        # output, but it must decode to the same data and stay close
        # in size.
        rng = random.Random(5)
        data = bytes(rng.choice(b"abcd") for _ in range(50_000))
        enc = Encoder()
        blob = b""
        for pos in range(0, len(data), 1000):
            blob += enc.feed(data[pos:pos + 1000])
        blob += enc.finish()
        self.assertEqual(decode(blob), data)
        self.assertLessEqual(len(blob), len(encode(data)) + 64)

    def test_giant_single_run_stays_bounded(self):
        # 3 MiB of one byte fed in 64 KiB chunks: the encoder must
        # flush along the way instead of buffering everything.
        enc = Encoder()
        emitted = 0
        chunk = b"q" * 65536
        for _ in range(48):
            emitted += len(enc.feed(chunk))
        self.assertGreater(emitted, 0)
        blob_tail = enc.finish()
        total = emitted + len(blob_tail)
        self.assertLess(total, 300)    # ~3 MiB in a few dozen packets


class TestCLI(unittest.TestCase):
    def _run_cli(self, args, stdin=b""):
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "rle.py"), *args],
            input=stdin, capture_output=True, cwd=HERE,
        )

    def test_stdin_stdout_round_trip(self):
        data = b"hello     world" + bytes(range(256)) * 4
        encoded = self._run_cli(["encode"], stdin=data)
        self.assertEqual(encoded.returncode, 0, encoded.stderr)
        decoded = self._run_cli(["decode"], stdin=encoded.stdout)
        self.assertEqual(decoded.returncode, 0, decoded.stderr)
        self.assertEqual(decoded.stdout, data)

    def test_file_round_trip(self):
        data = b"\x00" * 10000 + b"payload" + b"\xff" * 300
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.bin")
            packed = os.path.join(tmp, "in.rle")
            restored = os.path.join(tmp, "out.bin")
            with open(src, "wb") as handle:
                handle.write(data)
            result = self._run_cli(["encode", src, "-o", packed])
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self._run_cli(["decode", packed, "-o", restored])
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(restored, "rb") as handle:
                self.assertEqual(handle.read(), data)

    def test_stats_goes_to_stderr(self):
        result = self._run_cli(["encode", "--stats"], stdin=b"a" * 1000)
        self.assertEqual(result.returncode, 0)
        self.assertIn(b"1000 -> 4 bytes", result.stderr)
        self.assertEqual(result.stdout, b"\xff\x03\xe8a")

    def test_decode_corrupt_input_fails(self):
        result = self._run_cli(["decode"], stdin=b"\x05ab")
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"truncated", result.stderr)


if __name__ == "__main__":
    unittest.main()
