"""Bounded Content-Encoding decoding (gzip / deflate / identity).

Guarantees, for every input:
* decoded output never exceeds ``max_decoded`` (``fail`` raises, ``truncate`` stops exactly there);
* a single ``decompress`` call never produces more than ``CHUNK`` bytes, so intermediate
  buffers stay bounded no matter how compressible the input is (decompression bombs);
* compressed input is counted against ``max_compressed``;
* malformed, truncated or trailing-garbage streams raise ``DecodeError``.
"""

from __future__ import annotations

import zlib
from typing import Literal

CHUNK = 64 * 1024
MAX_GZIP_MEMBERS = 64
_GZIP_MAGIC = b"\x1f\x8b"


class DecodeError(ValueError):
    """Malformed, truncated or otherwise undecodable body."""


class UnsupportedEncoding(ValueError):
    """Content-Encoding other than gzip, deflate or identity (or stacked encodings)."""


class ResponseTooLarge(ValueError):
    """Decoded (or compressed) size exceeds the limit."""


class BoundedDecoder:
    def __init__(
        self,
        content_encoding: str | None,
        *,
        max_decoded: int,
        max_compressed: int | None = None,
        on_limit: Literal["fail", "truncate"] = "fail",
    ) -> None:
        enc = (content_encoding or "identity").strip().lower()
        if "," in enc:
            raise UnsupportedEncoding("stacked content encodings are not supported")
        if enc in ("", "identity"):
            self.mode = "identity"
        elif enc in ("gzip", "x-gzip"):
            self.mode = "gzip"
        elif enc == "deflate":
            self.mode = "deflate"
        else:
            raise UnsupportedEncoding("unsupported content encoding")
        self.max_decoded = max_decoded
        self.max_compressed = max_decoded if max_compressed is None else max_compressed
        self.on_limit = on_limit
        self.decoded = 0              # total bytes produced (bounded by max_decoded + 1)
        self.compressed = 0           # total raw bytes fed
        self.max_single_output = 0    # largest output of one decompress() call (tests)
        self.limit_reached = False    # truncate mode: stop reading
        self.members = 0
        self._obj: zlib._Decompress | None = None   # type: ignore[name-defined]
        self._pending = b""           # bytes buffered at a member boundary / deflate header
        self._started = False

    # ------------------------------------------------------------ public

    def feed(self, data: bytes) -> bytes:
        if self.limit_reached or not data:
            return b""
        self.compressed += len(data)
        if self.compressed > self.max_compressed:
            if self.on_limit == "truncate":
                self.limit_reached = True
                return b""
            raise ResponseTooLarge("compressed body exceeds the limit")
        if self.mode == "identity":
            return self._emit(data)
        return self._decode(data)

    def finish(self) -> bytes:
        """End of input. Raises DecodeError for a truncated/empty compressed stream."""
        if self.mode == "identity" or self.limit_reached:
            return b""
        if self.mode == "deflate" and self._obj is None:
            if self._pending:
                out = self._decode(b"", final=True)
                if self._obj is None or not self._obj.eof:
                    raise DecodeError("truncated deflate stream")
                return out
            raise DecodeError("empty deflate stream")
        if self.mode == "gzip":
            if self._pending:
                raise DecodeError("trailing data after gzip stream")
            if self.members == 0 or self._obj is None or not self._obj.eof:
                raise DecodeError("truncated gzip stream")
            return b""
        if self._obj is None or not self._obj.eof:
            raise DecodeError("truncated deflate stream")
        return b""

    # ------------------------------------------------------------ internals

    def _emit(self, piece: bytes) -> bytes:
        self.max_single_output = max(self.max_single_output, len(piece))
        room = self.max_decoded - self.decoded
        if len(piece) > room:
            if self.on_limit == "truncate":
                self.decoded = self.max_decoded
                self.limit_reached = True
                return piece[:room]
            self.decoded += len(piece)
            raise ResponseTooLarge("decoded body exceeds the limit")
        self.decoded += len(piece)
        return piece

    def _new_member(self) -> None:
        self.members += 1
        if self.members > MAX_GZIP_MEMBERS:
            raise DecodeError("too many gzip members")
        self._obj = zlib.decompressobj(16 + zlib.MAX_WBITS)

    def _start_deflate(self, head: bytes) -> None:
        # zlib-wrapped if the first two bytes form a valid zlib header, else raw deflate.
        is_zlib = len(head) >= 2 and (head[0] & 0x0F) == 8 and ((head[0] << 8) | head[1]) % 31 == 0
        self._obj = zlib.decompressobj(zlib.MAX_WBITS if is_zlib else -zlib.MAX_WBITS)

    def _decode(self, data: bytes, final: bool = False) -> bytes:
        out: list[bytes] = []
        buf = self._pending + data
        self._pending = b""
        try:
            while buf and not self.limit_reached:
                if self._obj is None or self._obj.eof:
                    if self.mode == "deflate":
                        if self._obj is not None:              # eof already: anything is garbage
                            raise DecodeError("trailing data after deflate stream")
                        if len(buf) < 2 and not final:
                            self._pending = buf
                            break
                        self._start_deflate(buf)
                    else:                                      # gzip: next member?
                        if len(buf) < 2:
                            self._pending = buf
                            break
                        if buf[:2] != _GZIP_MAGIC:
                            raise DecodeError("trailing data after gzip stream"
                                              if self.members else "not a gzip stream")
                        self._new_member()
                assert self._obj is not None
                while not self.limit_reached:
                    limit = min(CHUNK, self.max_decoded - self.decoded + 1)
                    piece = self._obj.decompress(buf, limit)
                    out.append(self._emit(piece))
                    if self._obj.eof:
                        buf = self._obj.unused_data
                        break
                    buf = self._obj.unconsumed_tail
                    # Stop only when input is exhausted AND the call was not output-capped
                    # (a capped call may leave pending output even with no input left).
                    if not buf and len(piece) < limit:
                        break
        except zlib.error as exc:
            raise DecodeError("corrupt compressed stream") from exc
        return b"".join(out)
