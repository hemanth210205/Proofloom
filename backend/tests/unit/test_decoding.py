"""BoundedDecoder: valid, malformed, truncated and concatenated gzip; deflate edge cases; bombs."""

from __future__ import annotations

import gzip
import os
import zlib

import pytest

from proofloom.tools.decoding import (
    CHUNK,
    BoundedDecoder,
    DecodeError,
    ResponseTooLarge,
    UnsupportedEncoding,
)

LIMIT = 1_000_000


def run(enc: str | None, data: bytes, *, max_decoded: int = LIMIT,
        max_compressed: int | None = None,
        on_limit: str = "fail", chunk: int = 4096) -> tuple[bytes, BoundedDecoder]:
    dec = BoundedDecoder(enc, max_decoded=max_decoded,
                         max_compressed=max_compressed if max_compressed is not None else LIMIT,
                         on_limit=on_limit)  # type: ignore[arg-type]
    out = bytearray()
    for i in range(0, len(data), chunk):
        out += dec.feed(data[i:i + chunk])
        if dec.limit_reached:
            return bytes(out), dec
    out += dec.finish()
    return bytes(out), dec


def raw_deflate(data: bytes) -> bytes:
    obj = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return obj.compress(data) + obj.flush()


PAYLOAD = b"The quick brown fox. " * 500


# ---------------------------------------------------------------- valid

@pytest.mark.parametrize(("enc", "encode"), [
    (None, lambda d: d),
    ("identity", lambda d: d),
    ("gzip", lambda d: gzip.compress(d, mtime=0)),
    ("x-gzip", lambda d: gzip.compress(d, mtime=0)),
    ("deflate", zlib.compress),                 # zlib-wrapped
    ("deflate", raw_deflate),                   # raw deflate (common in the wild)
    ("GZIP", lambda d: gzip.compress(d, mtime=0)),
])
@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_valid_streams(enc: str | None, encode, chunk: int) -> None:  # noqa: ANN001
    out, _ = run(enc, encode(PAYLOAD), chunk=chunk)
    assert out == PAYLOAD


def test_concatenated_gzip_members() -> None:
    data = gzip.compress(b"part one ", mtime=0) + gzip.compress(b"part two", mtime=0)
    out, dec = run("gzip", data, chunk=5)
    assert out == b"part one part two" and dec.members == 2
    many = b"".join(gzip.compress(bytes([65 + i]), mtime=0) for i in range(10))
    assert run("gzip", many)[0] == b"ABCDEFGHIJ"


# ---------------------------------------------------------------- malformed

@pytest.mark.parametrize(("enc", "data"), [
    ("gzip", b"not gzip at all"),                                       # bad magic
    ("gzip", b"\x1f\x8b\x09" + b"\x00" * 20),                           # bad method/header
    ("gzip", gzip.compress(PAYLOAD, mtime=0)[:-10]),                    # truncated
    ("gzip", gzip.compress(PAYLOAD, mtime=0)[:30]),                     # truncated early
    ("gzip", gzip.compress(PAYLOAD, mtime=0) + b"garbage!"),            # trailing garbage
    ("gzip", b""),                                                      # empty gzip body
    ("gzip", b"\x1f"),                                                  # half a magic
    ("deflate", zlib.compress(PAYLOAD)[:-5]),                           # truncated zlib
    ("deflate", raw_deflate(PAYLOAD)[:20]),                             # truncated raw
    ("deflate", zlib.compress(PAYLOAD) + b"xx"),                        # trailing data
    ("deflate", b"\xff\xff\xff\xff\xff\xff"),                           # corrupt
    ("deflate", b""),                                                   # empty
])
def test_malformed_streams_raise_decode_error(enc: str, data: bytes) -> None:
    with pytest.raises(DecodeError):
        run(enc, data)


def test_crc_mismatch() -> None:
    good = bytearray(gzip.compress(PAYLOAD, mtime=0))
    good[-8] ^= 0xFF                                  # flip a CRC32 byte
    with pytest.raises(DecodeError):
        run("gzip", bytes(good))


def test_length_mismatch() -> None:
    good = bytearray(gzip.compress(PAYLOAD, mtime=0))
    good[-1] ^= 0x01                                  # ISIZE
    with pytest.raises(DecodeError):
        run("gzip", bytes(good))


@pytest.mark.parametrize("enc", ["br", "zstd", "compress", "gzip, gzip", "gzip,deflate"])
def test_unsupported_encodings(enc: str) -> None:
    with pytest.raises(UnsupportedEncoding):
        BoundedDecoder(enc, max_decoded=LIMIT)


# ---------------------------------------------------------------- bombs & limits

def _bomb(size: int, wrap: str) -> bytes:
    zeros = b"\x00" * size
    return gzip.compress(zeros, compresslevel=9, mtime=0) if wrap == "gzip" else zlib.compress(
        zeros, 9)


@pytest.mark.parametrize("enc", ["gzip", "deflate"])
def test_decompression_bomb_is_bounded(enc: str) -> None:
    bomb = _bomb(200 * 1024 * 1024, enc)              # ~200 MB of zeros, ~200 KB compressed
    assert len(bomb) < 300_000
    with pytest.raises(ResponseTooLarge):
        run(enc, bomb, max_decoded=LIMIT)
    dec = BoundedDecoder(enc, max_decoded=LIMIT, max_compressed=LIMIT)
    with pytest.raises(ResponseTooLarge):
        for i in range(0, len(bomb), 64 * 1024):
            dec.feed(bomb[i:i + 64 * 1024])
    assert dec.decoded <= LIMIT + 1                   # stopped immediately past the cap
    assert dec.max_single_output <= CHUNK             # bounded intermediate buffers


def test_many_member_bomb_is_bounded() -> None:
    member = gzip.compress(b"\x00" * (1024 * 1024), compresslevel=9, mtime=0)
    with pytest.raises((ResponseTooLarge, DecodeError)):
        run("gzip", member * 200, max_decoded=LIMIT)


def test_member_limit() -> None:
    members = b"".join(gzip.compress(b"a", mtime=0) for _ in range(65))
    with pytest.raises(DecodeError):
        run("gzip", members)


def test_compressed_input_cap() -> None:
    noise = os.urandom(200_000)                       # incompressible
    with pytest.raises(ResponseTooLarge):
        run(None, noise, max_decoded=10**9, max_compressed=100_000)


def test_identity_over_cap() -> None:
    with pytest.raises(ResponseTooLarge):
        run(None, b"x" * (LIMIT + 1))


@pytest.mark.parametrize("enc", [None, "gzip", "deflate"])
def test_truncate_mode_returns_exactly_the_cap(enc: str | None) -> None:
    data = b"y" * 300_000
    encoded = {None: data, "gzip": gzip.compress(data, mtime=0),
               "deflate": zlib.compress(data)}[enc]
    out, dec = run(enc, encoded, max_decoded=100_000, on_limit="truncate")
    assert out == data[:100_000] and dec.limit_reached
    assert dec.feed(b"more") == b""                   # stays stopped
