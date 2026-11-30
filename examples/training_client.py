"""Example training-side client for the aggregation API.

Simulates ``num_cards`` workers that push shard gradients for a few steps,
including one mixed-precision overflow. Every shard is reported as an
**int8** payload: each shard is quantized against the unsigned scale
``max(abs(x)) / 127`` and sent as Base64 signed bytes plus the scale,
instead of a full-precision float list.

Residual protocol (per card/shard):

1. Before quantizing, the residual left over from the previous step on the
   same card/shard is added to this step's gradient.
2. The quantization input minus the value the server will decode
   (``scale * int8``) becomes this step's residual.
3. The residual is staged, not committed: it is carried forward only after
   the step is published (new weights version). If the step is skipped
   because of an overflow, the old residual stays in place.
4. A (card, shard) pair is quantized at most once per step, so a residual
   is carried over at most once; retransmissions reuse the exact original
   message and never re-quantize or cache full-precision gradients.

Usage:
    python examples/training_client.py [base_url]
"""

from __future__ import annotations

import base64
import sys
import time

import numpy as np
import requests

INT8_MAX = 127
TERMINAL_STATUSES = ("updated", "skipped")


class ResidualQuantizer:
    """Per-(card, shard) residual store and int8 quantization."""

    def __init__(self, num_cards: int, num_shards: int, shard_size: int):
        self._shard_size = shard_size
        self._residuals = {
            (card, shard): np.zeros(shard_size, dtype=np.float64)
            for card in range(num_cards)
            for shard in range(num_shards)
        }
        # Keys quantized for the step currently in flight; guarantees the
        # at-most-one carry-over rule and blocks re-quantization on retries.
        self._quantized_in_step: set[tuple[int, int]] = set()
        # Residuals produced by the in-flight step, kept apart from the
        # committed ones until publication is confirmed.
        self._staged: dict[tuple[int, int], np.ndarray] = {}

    def build_payload(
        self,
        step: int,
        card: int,
        shard: int,
        gradient: np.ndarray,
        sample_count: int,
    ) -> dict:
        """Quantize one shard for a step, adding the carried residual.

        Calling twice for the same (card, shard) on the same step raises:
        retries must reuse the original payload instead of re-quantizing.
        """
        key = (card, shard)
        if key in self._quantized_in_step:
            raise RuntimeError(
                f"shard {key} was already quantized for step {step}; "
                "retransmit the original payload instead"
            )
        self._quantized_in_step.add(key)

        # 1. fold in the residual carried from the same card/shard.
        quant_input = np.asarray(gradient, dtype=np.float64) + self._residuals[key]

        # 2. unsigned symmetric scale over [-127, 127]; zero gradients stay
        #    exact (scale 0, all-zero byte string).
        max_abs = float(np.max(np.abs(quant_input)))
        scale = max_abs / INT8_MAX
        if max_abs == 0.0:
            quantized = np.zeros(self._shard_size, dtype=np.int8)
        else:
            quantized = np.round(quant_input / scale).clip(
                -INT8_MAX, INT8_MAX
            ).astype(np.int8)

        decoded = scale * quantized.astype(np.float64)
        # 3. stage this step's residual; commit happens only on publication.
        self._staged[key] = quant_input - decoded

        return {
            "step": step,
            "card_id": card,
            "shard_id": shard,
            "sample_count": int(sample_count),
            "gradient_int8": _encode_int8(quantized),
            "scale": scale,
        }

    def commit_step(self) -> None:
        """After weights are published, carry every staged residual forward."""
        for key, residual in self._staged.items():
            self._residuals[key] = residual
        self._staged.clear()
        self._quantized_in_step.clear()

    def retain_step(self) -> None:
        """On an overflow skip, drop the staged residual and keep the old one."""
        self._staged.clear()
        self._quantized_in_step.clear()

    def residual(self, card: int, shard: int) -> np.ndarray:
        return self._residuals[(card, shard)].copy()


def _encode_int8(values: np.ndarray) -> str:
    # tobytes() emits two's-complement bytes, matching signed int8 decoding.
    return base64.b64encode(np.asarray(values, dtype=np.int8).tobytes()).decode(
        "ascii"
    )


def post_with_retry(
    base_url: str, payload: dict, timeout: float = 10.0, max_attempts: int = 3
) -> dict:
    """POST one report.

    On a timeout the original message is retransmitted verbatim: the client
    never re-quantizes and never caches full-precision gradients for retry.
    A response of any kind (including 409 stale/duplicate) means the server
    was reached, so it is returned to the caller instead of being retried.
    """
    last_exc: Exception | None = None
    for _ in range(max_attempts):
        try:
            resp = requests.post(
                f"{base_url}/submit", json=payload, timeout=timeout
            )
            resp.raise_for_status()
            return resp.json()
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
    raise RuntimeError(
        f"submit for step {payload.get('step')} failed after "
        f"{max_attempts} attempts: {last_exc}"
    )


def wait_step_terminal(
    base_url: str, step: int, timeout: float = 10.0
) -> dict:
    """Poll /status until `step` is finished (published) or skipped.

    Clients must only start the next step after confirming this step's
    outcome through /submit or /status.
    """
    while True:
        body = requests.get(f"{base_url}/status", timeout=timeout).json()
        if body["current_step"] > step:
            return body
        time.sleep(0.2)


def run_demo(base_url: str, num_steps: int = 3) -> None:
    status = requests.get(f"{base_url}/status", timeout=10).json()
    num_cards = status["num_cards"]
    num_shards = status["num_shards"]
    shard_size = (
        len(requests.get(f"{base_url}/weights", timeout=10).json()["weights"])
        // num_shards
    )
    print(
        f"task: {num_cards} cards x {num_shards} shards "
        f"(shard_size={shard_size}), current step {status['current_step']}"
    )

    rng = np.random.default_rng(42)
    quantizer = ResidualQuantizer(num_cards, num_shards, shard_size)
    first_step = status["current_step"]

    for step in range(first_step, first_step + num_steps):
        # Card 1 overflows on the second simulated step.
        if step == first_step + 1:
            resp = requests.post(
                f"{base_url}/submit",
                json={
                    "step": step,
                    "card_id": 1,
                    "shard_id": 0,
                    "overflow": True,
                },
                timeout=10,
            )
            resp.raise_for_status()
            skipped = resp.json()
            print(f"step {step}: card 1 overflow -> {skipped['status']}")
            # Overflow skips the whole step: staged residuals are discarded
            # and each card/shard keeps its previous residual.
            quantizer.retain_step()
            status = wait_step_terminal(base_url, step)
            assert status["last_result"]["step"] == step
            assert status["last_result"]["skipped"] is True
            continue

        # Out-of-order submission across cards and shards; every shard is
        # quantized exactly once for this step.
        order = [
            (card, shard)
            for shard in range(num_shards)
            for card in range(num_cards)
        ]
        rng.shuffle(order)
        terminal = None
        payloads: dict[tuple[int, int], dict] = {}
        for card, shard in order:
            gradient = rng.normal(size=shard_size)
            payload = quantizer.build_payload(
                step=step,
                card=card,
                shard=shard,
                gradient=gradient,
                sample_count=int(rng.integers(32, 256)),
            )
            payloads[(card, shard)] = payload
            body = post_with_retry(base_url, payload)
            if body["status"] in TERMINAL_STATUSES:
                terminal = body

        if terminal is None:
            # The last shard's /submit response normally carries the result;
            # confirm via /status if it did not.
            status = wait_step_terminal(base_url, step)
        else:
            assert terminal["reported_step"] == step
            status = requests.get(f"{base_url}/status", timeout=10).json()

        result = status["last_result"]
        assert result["step"] == step
        if result["skipped"]:
            quantizer.retain_step()
            print(f"step {step}: skipped, old residuals retained")
        else:
            # Only now, after publication, are this step's residuals carried
            # forward into the next step's quantization input.
            quantizer.commit_step()
            print(
                f"step {step}: updated to weights v{result['new_version']}, "
                f"residuals carried forward"
            )

    final = requests.get(f"{base_url}/status", timeout=10).json()
    weights = requests.get(f"{base_url}/weights", timeout=10).json()
    print("final status:", final)
    print("published weights version:", weights["weights_version"])


def main(base_url: str = "http://localhost:8000") -> None:
    run_demo(base_url)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
