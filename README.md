# Run-Length Encoder

Run-length encoding (RLE) for bytes and text in pure Python —
standard library only, no dependencies. Includes a one-shot API, a
constant-memory streaming API, and a small CLI.

RLE shines on data with long repeated runs (sparse binary, bitmaps,
simple graphics, padded records) and is honest about the rest:
incompressible data grows by at most about 0.8%.

## Usage

As a library:

```python
from rle import encode, decode, encode_text, decode_text

blob = encode(b"aaaaaaaaaabbb")        # 5 bytes
assert decode(blob) == b"aaaaaaaaaabbb"
assert decode_text(encode_text("héllo")) == "héllo"
```

Streaming, with arbitrary chunk boundaries and bounded memory:

```python
from rle import Encoder, Decoder

enc = Encoder()
out = enc.feed(chunk1) + enc.feed(chunk2) + enc.finish()

dec = Decoder()
raw = dec.feed(out_piece) + dec.finish()   # finish() validates the stream
```

Runs split across chunks are merged back into single packets, packets
split across chunks are buffered, and even a multi-gigabyte single run
fed in small pieces is flushed incrementally instead of buffered.

From the command line:

```bash
python3 rle.py encode input.bin -o input.rle
python3 rle.py decode input.rle -o input.bin
cat input.bin | python3 rle.py encode > input.rle   # stdin/stdout
python3 rle.py encode --stats input.bin > input.rle # sizes to stderr
```

## Format

The encoded form is a headerless stream of packets. Each packet starts
with one control byte `C`:

| Control byte  | Meaning                                                        |
|---------------|----------------------------------------------------------------|
| `0x00..0x7F`  | Literal packet: next `C + 1` bytes (1..128) copied verbatim.  |
| `0x80..0xFE`  | Short run: next byte repeated `C - 0x80 + 3` times (3..129). |
| `0xFF`        | Long run: next two bytes are a big-endian count `N` (1..65535); the byte after them is repeated `N` times. |

Design choices:

- A run packet costs 2 bytes, so runs shorter than 3 are never encoded
  as runs — they ride inside literal packets.
- Literal packets carry up to 128 bytes per control byte, which caps
  worst-case growth on incompressible data at roughly 0.8%.
- No header or trailer: empty input encodes to empty output.
- Decoding is strict — a truncated packet raises `ValueError` instead
  of silently returning partial data.

## How it works

The encoder finds runs with a compiled regex (`(.)\1{2,}`), so the
scanning happens in C and Python only assembles packets. The decoder
walks packets and expands runs with bytes multiplication.

## Benchmark

`python3 benchmark.py` (best of 3 rounds, ~4 MiB inputs, shared-CPU
VM — treat the absolute numbers as indicative, the ratios are the
point):

```
long runs                     4,286,295 B ->      6,652 B ( 0.16%)  encode    18.7 MiB/s  decode 2129.3 MiB/s
text-like                     3,727,335 B ->  3,756,455 B (100.78%)  encode    10.9 MiB/s  decode   402.8 MiB/s
sparse binary (99% zeros)     4,194,304 B ->    187,212 B ( 4.46%)  encode    13.5 MiB/s  decode    41.9 MiB/s
random (incompressible)       4,194,304 B ->  4,227,044 B (100.78%)  encode    12.2 MiB/s  decode   484.6 MiB/s
```

Honest reading: text and random data do not compress with RLE at all
(they grow by the expected ~0.8%) — use a real compressor such as
`zlib` for those. Where runs exist, ratios are excellent and decoding
is far faster than encoding. Sparse-binary decoding is the slowest
case because it is made of many small packets.

## Tests

```bash
python3 -m unittest -v
```

36 tests: round-trips for empty/single-byte/alternating/all-256-values
inputs, run lengths around every packet boundary (129/130, 65535/65536,
200000), randomized and structured fuzz round-trips, the
incompressible-growth bound, strict-decode errors, streaming with
byte-at-a-time and odd chunk sizes, run merging across chunks,
bounded memory on a giant single run, and CLI file/stdin round-trips.

## License

MIT — see [LICENSE](LICENSE).
