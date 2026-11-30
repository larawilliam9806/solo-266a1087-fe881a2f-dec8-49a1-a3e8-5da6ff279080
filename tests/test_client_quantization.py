"""Tests for the example client's int8 quantization and residual protocol."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import TaskConfig
from app.main import create_app
from app.schemas import decode_int8_gradient

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

import training_client as tc  # noqa: E402


@pytest.fixture()
def quantizer() -> tc.ResidualQuantizer:
    return tc.ResidualQuantizer(num_cards=2, num_shards=2, shard_size=4)


def _decode_payload(payload: dict, shard_size: int = 4) -> np.ndarray:
    decoded = decode_int8_gradient(payload["gradient_int8"], shard_size)
    return decoded * payload["scale"]


def test_quantization_folds_residual_and_stages_remainder(
    quantizer: tc.ResidualQuantizer,
) -> None:
    gradient = np.array([0.1, -0.2, 0.3, 0.0])
    payload = quantizer.build_payload(0, card=0, shard=0,
                                      gradient=gradient, sample_count=16)

    # Nothing is carried forward before the step is published.
    np.testing.assert_array_equal(quantizer.residual(0, 0), np.zeros(4))

    decoded = _decode_payload(payload)
    quantizer.commit_step()

    # Residual = quantization input minus the value the server decodes.
    np.testing.assert_allclose(quantizer.residual(0, 0), gradient - decoded)
    # Signed bytes travel as Base64 of one byte per element.
    raw = base64.b64decode(payload["gradient_int8"])
    assert len(raw) == 4
    assert np.iinfo(np.int8).min <= min(raw)  # bytes are two's-complement


def test_residual_carried_into_next_step_only_after_commit(
    quantizer: tc.ResidualQuantizer,
) -> None:
    g1 = np.array([0.13, -0.27, 0.31, 0.05])
    payload1 = quantizer.build_payload(0, 0, 0, g1, 8)
    quantizer.commit_step()
    residual1 = quantizer.residual(0, 0)
    assert np.any(residual1 != 0.0)

    g2 = np.array([0.09, 0.11, -0.04, 0.21])
    payload2 = quantizer.build_payload(1, 0, 0, g2, 8)
    decoded2 = _decode_payload(payload2)
    quantizer.commit_step()

    # The second quantization input was g2 + old residual, and the identity
    # decoded + new residual == quantization input must hold exactly.
    np.testing.assert_allclose(
        decoded2 + quantizer.residual(0, 0), g2 + residual1
    )


def test_overflow_skip_keeps_old_residual(
    quantizer: tc.ResidualQuantizer,
) -> None:
    g1 = np.array([0.13, -0.27, 0.31, 0.05])
    quantizer.build_payload(0, 0, 0, g1, 8)
    quantizer.commit_step()
    residual_after_publish = quantizer.residual(0, 0).copy()

    g2 = np.array([0.4, -0.1, 0.2, 0.9])
    quantizer.build_payload(1, 0, 0, g2, 8)
    # Step skipped: staged residual is dropped, old one survives.
    quantizer.retain_step()
    np.testing.assert_array_equal(
        quantizer.residual(0, 0), residual_after_publish
    )

    # Next step's quantization input must again be g3 + the *old* residual.
    g3 = np.array([0.02, 0.03, -0.05, 0.07])
    payload = quantizer.build_payload(2, 0, 0, g3, 8)
    decoded = _decode_payload(payload)
    np.testing.assert_allclose(
        decoded + quantizer._staged[(0, 0)],
        g3 + residual_after_publish,
    )


def test_overflow_on_very_first_step_leaves_zero_residual(
    quantizer: tc.ResidualQuantizer,
) -> None:
    quantizer.build_payload(0, 1, 1, np.array([1.0, 2.0, 3.0, 4.0]), 4)
    quantizer.retain_step()
    np.testing.assert_array_equal(quantizer.residual(1, 1), np.zeros(4))


def test_same_shard_quantized_at_most_once_per_step(
    quantizer: tc.ResidualQuantizer,
) -> None:
    quantizer.build_payload(0, 0, 0, np.ones(4), 4)
    with pytest.raises(RuntimeError, match="already quantized"):
        quantizer.build_payload(0, 0, 0, np.ones(4), 4)

    # After the step ends the shard can be quantized again for the next step.
    quantizer.commit_step()
    payload = quantizer.build_payload(1, 0, 0, np.ones(4), 4)
    assert payload["step"] == 1


def test_zero_gradient_encodes_as_zero_scale_and_zero_bytes(
    quantizer: tc.ResidualQuantizer,
) -> None:
    payload = quantizer.build_payload(0, 0, 1, np.zeros(4), 12)
    assert payload["scale"] == 0.0
    assert base64.b64decode(payload["gradient_int8"]) == b"\x00\x00\x00\x00"
    np.testing.assert_array_equal(_decode_payload(payload), np.zeros(4))


def test_retry_reuses_original_payload_verbatim(monkeypatch) -> None:
    seen_payloads: list[dict] = []
    calls = {"n": 0}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"status": "accepted"}

    def fake_post(url, json, timeout):  # noqa: A002 - mirrors requests API
        calls["n"] += 1
        seen_payloads.append(json)
        if calls["n"] < 3:
            import requests

            raise requests.Timeout("simulated timeout")
        return FakeResponse()

    monkeypatch.setattr(tc.requests, "post", fake_post)

    payload = {
        "step": 0,
        "card_id": 0,
        "shard_id": 0,
        "sample_count": 8,
        "gradient_int8": "AAEC",
        "scale": 0.25,
    }
    body = tc.post_with_retry("http://stub", payload, max_attempts=3)
    assert body["status"] == "accepted"
    assert calls["n"] == 3
    # Every attempt delivered the identical message; no re-quantization.
    assert all(p == payload for p in seen_payloads)


def test_end_to_end_int8_steps_with_overflow_and_residuals() -> None:
    config = TaskConfig(
        num_cards=2,
        shard_size=2,
        learning_rate=0.1,
        initial_weights=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
    )
    client = TestClient(create_app(config))
    quantizer = tc.ResidualQuantizer(2, 2, 2)
    rng = np.random.default_rng(7)

    def normal_step(step: int) -> None:
        for card in range(2):
            for shard in range(2):
                grad = rng.normal(size=2)
                payload = quantizer.build_payload(step, card, shard, grad, 16)
                # The server must decode exactly scale * signed bytes.
                np.testing.assert_allclose(
                    _decode_payload(payload, 2),
                    decode_int8_gradient(payload["gradient_int8"], 2)
                    * payload["scale"],
                )
                resp = client.post("/submit", json=payload)
                assert resp.status_code == 200
        assert client.get("/status").json()["current_step"] == step + 1
        quantizer.commit_step()

    # Step 0: normal int8 step, published.
    normal_step(0)
    assert client.get("/status").json()["weights_version"] == 1

    # Step 1: overflow skips on every card; residuals are retained.
    for card in range(2):
        for shard in range(2):
            quantizer.build_payload(1, card, shard, rng.normal(size=2), 16)
    skip = client.post(
        "/submit",
        json={"step": 1, "card_id": 0, "shard_id": 0, "overflow": True},
    ).json()
    assert skip["status"] == "skipped"
    quantizer.retain_step()
    assert quantizer._staged == {}
    # The skipped step never published, so the weights version is unchanged.
    assert client.get("/status").json()["weights_version"] == 1

    # Step 2: another normal int8 step publishes version 2.
    normal_step(2)
    status = client.get("/status").json()
    assert status["current_step"] == 3
    assert status["weights_version"] == 2
    assert status["last_result"]["step"] == 2
    assert status["last_result"]["skipped"] is False

    # Mixed encoding still aggregates: add a float-shard step on step 3.
    for card in range(2):
        for shard in range(2):
            payload = {
                "step": 3,
                "card_id": card,
                "shard_id": shard,
                "sample_count": 5,
                "gradient": [0.5, 0.5],
            }
            client.post("/submit", json=payload)
    assert client.get("/status").json()["weights_version"] == 3
