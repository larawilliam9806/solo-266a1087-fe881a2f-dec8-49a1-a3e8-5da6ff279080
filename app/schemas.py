"""Pydantic request models for gradient shard submissions."""

from __future__ import annotations

import base64
import binascii

import numpy as np
from pydantic import BaseModel, Field


class Int8DecodeError(ValueError):
    """Raised when an int8 shard payload is not a decodable Base64 blob."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def decode_int8_gradient(
    payload: str, expected_size: int
) -> np.ndarray:
    """Decode a Base64 blob of signed int8 bytes into a float64 shard.

    The wire format is ``base64standard``-encoded raw two's-complement
    int8 bytes (one byte per element), decoded as a signed ``int8`` array
    and widened to float64 without applying any scale; callers multiply by
    the reported scale themselves.
    """
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Int8DecodeError(
            "bad_int8_encoding",
            "gradient_int8 must be valid Base64-encoded signed bytes",
        ) from exc

    if len(raw) != expected_size:
        raise Int8DecodeError(
            "bad_gradient_length",
            f"gradient_int8 must decode to {expected_size} signed bytes, "
            f"got {len(raw)}",
        )

    # frombuffer interprets the bytes as two's-complement signed int8.
    return np.frombuffer(raw, dtype=np.int8).astype(np.float64)


class SubmissionRequest(BaseModel):
    """One gradient shard (or an overflow notice) reported by one card.

    A report with ``overflow=true`` means the card hit a gradient overflow on
    this step; ``gradient`` / ``gradient_int8`` / ``sample_count`` are then
    ignored.

    A non-overflow shard is carried either as a plain float list in
    ``gradient`` or, to save uplink bandwidth on large shards, as Base64
    signed-int8 bytes in ``gradient_int8`` together with a positive
    ``scale``; the server reconstructs ``scale * int8_bytes`` before the
    usual sample-weighted aggregation. Float and int8 shards may be mixed
    freely within the same step.
    """

    step: int = Field(ge=0, description="Training step this report belongs to.")
    card_id: int = Field(ge=0, description="Zero-based card index.")
    shard_id: int = Field(ge=0, description="Zero-based weight shard index.")
    sample_count: int = Field(
        default=0,
        ge=0,
        description="Number of samples processed by this card on this step.",
    )
    gradient: list[float] | None = Field(
        default=None,
        description="Average gradient shard; length must equal shard_size.",
    )
    gradient_int8: str | None = Field(
        default=None,
        description=(
            "Base64-encoded signed int8 bytes of the quantized shard "
            "(one byte per element). Requires a positive 'scale'."
        ),
    )
    scale: float | None = Field(
        default=None,
        description="Quantization scale: decoded gradient = scale * int8 bytes.",
    )
    overflow: bool = Field(
        default=False,
        description="Set to true when this card's gradient overflowed on this step.",
    )
