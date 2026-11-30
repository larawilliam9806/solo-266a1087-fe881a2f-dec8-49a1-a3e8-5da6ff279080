"""Tests for the optional int8 (Base64 signed bytes + scale) reporting."""

from __future__ import annotations

import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import TaskConfig
from app.main import create_app
from app.schemas import decode_int8_gradient
from test_aggregator import _all_shards, _shard


@pytest.fixture()
def client() -> TestClient:
    # 3 cards x 2 shards of size 2 -> weight size 4.
    config = TaskConfig(
        num_cards=3,
        shard_size=2,
        learning_rate=0.1,
        initial_weights=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
    )
    return TestClient(create_app(config))


def _int8_shard(
    card: int,
    shard: int,
    values: list[int],
    scale: float,
    count: int,
    step: int = 0,
) -> dict:
    blob = base64.b64encode(np.array(values, dtype=np.int8).tobytes()).decode()
    return {
        "step": step,
        "card_id": card,
        "shard_id": shard,
        "sample_count": count,
        "gradient_int8": blob,
        "scale": scale,
    }


def _int8_full_step(
    step: int, values_per_card: dict[int, list[int]], scale: float, count: int
) -> list[dict]:
    """All six shards of a step, every card encoded as int8."""
    out = []
    for card in range(3):
        for shard in range(2):
            start = shard * 2
            out.append(
                _int8_shard(
                    card,
                    shard,
                    values_per_card[card][start : start + 2],
                    scale,
                    count,
                    step,
                )
            )
    return out


def test_decode_int8_signed_bytes_roundtrip() -> None:
    # Negative values must survive two's-complement byte encoding.
    blob = base64.b64encode(
        np.array([-128, -1, 0, 1, 127], dtype=np.int8).tobytes()
    ).decode()
    decoded = decode_int8_gradient(blob, 5)
    np.testing.assert_array_equal(decoded, [-128.0, -1.0, 0.0, 1.0, 127.0])


def test_pure_int8_step_weighted_update(client: TestClient) -> None:
    # scale 0.5: decoded per-card gradients are [0.5,0.5,...], [1,1,...],
    # [1.5,1.5,...]; weighted mean with equal counts is 1.0 everywhere.
    values = {
        0: [1, 1, 1, 1],
        1: [2, 2, 2, 2],
        2: [3, 3, 3, 3],
    }
    submissions = _int8_full_step(0, values, scale=0.5, count=10)
    last = None
    for sub in submissions:
        last = client.post("/submit", json=sub).json()
    assert last["status"] == "updated"
    assert last["weights_version"] == 1

    expected = np.array([1.0, 2.0, 3.0, 4.0]) - 0.1 * 1.0
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(weights, expected)


def test_mixed_float_and_int8_in_one_step(client: TestClient) -> None:
    # Card 0 uses float shards, cards 1/2 use int8 shards.
    submissions = []
    for shard in range(2):
        submissions.append(
            _shard(0, shard, [1.0, 1.0], 10, step=0)
        )
        submissions.append(
            _int8_shard(1, shard, [2, 2], scale=1.0, count=10)
        )
        # scale 0.5 * [6, 6] decodes to [3, 3].
        submissions.append(
            _int8_shard(2, shard, [6, 6], scale=0.5, count=10)
        )
    order = [4, 0, 2, 5, 1, 3]
    last = None
    for index in order:
        last = client.post("/submit", json=submissions[index]).json()
    assert last["status"] == "updated"

    # Mean gradient = (1 + 2 + 3) / 3 = 2.
    expected = np.array([1.0, 2.0, 3.0, 4.0]) - 0.1 * 2.0
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(weights, expected)


def test_int8_retransmission_first_wins(client: TestClient) -> None:
    first = _int8_shard(0, 0, [2, 2], scale=0.5, count=10)  # decodes to [1,1]
    assert client.post("/submit", json=first).json()["status"] == "accepted"

    # Retransmission carries different bytes/scale: acknowledged, ignored.
    retry = _int8_shard(0, 0, [9, 9], scale=9.0, count=99)
    body = client.post("/submit", json=retry).json()
    assert body["duplicate"] is True
    assert body["status"] == "duplicate"

    # Fill the rest with decoded [1, 1] shards; the update must reflect the
    # first int8 submission, not the retransmitted one.
    for card in range(3):
        for shard in range(2):
            if (card, shard) == (0, 0):
                continue
            client.post("/submit", json=_shard(card, shard, [1.0, 1.0], 10))
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(
        weights, np.array([1.0, 2.0, 3.0, 4.0]) - 0.1
    )


def test_int8_overflow_skips_step_and_keeps_weights(client: TestClient) -> None:
    client.post("/submit", json=_int8_shard(0, 0, [4, 4], 0.25, 10))
    assert client.get("/status").json()["received_shards"] == 1

    resp = client.post(
        "/submit",
        json={"step": 0, "card_id": 2, "shard_id": 0, "overflow": True},
    )
    body = resp.json()
    assert body["status"] == "skipped"
    assert body["weights_version"] == 0
    assert client.get("/status").json()["received_shards"] == 0
    assert client.get("/weights").json()["weights"] == [1.0, 2.0, 3.0, 4.0]


def test_int8_validation_errors(client: TestClient) -> None:
    # Missing scale.
    resp = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient_int8": base64.b64encode(b"\x01\x02").decode(),
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "missing_scale"

    # Non-positive / non-finite scale.
    for bad_scale in (0.0, -1.0):
        resp = client.post(
            "/submit",
            json=_int8_shard(0, 0, [1, 1], bad_scale, 10),
        )
        assert resp.status_code == 422
        assert resp.json()["error"] == "bad_scale"

    # Scale alongside a float shard.
    resp = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "scale": 0.5,
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "unexpected_scale"

    # Both encodings in one report.
    resp = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient": [1.0, 1.0],
            "gradient_int8": base64.b64encode(b"\x01\x02").decode(),
            "scale": 0.5,
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "ambiguous_gradient"

    # Neither encoding.
    resp = client.post(
        "/submit",
        json={"step": 0, "card_id": 0, "shard_id": 0, "sample_count": 10},
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "missing_gradient"

    # Malformed Base64.
    resp = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 10,
            "gradient_int8": "!!!not base64!!!",
            "scale": 0.5,
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "bad_int8_encoding"

    # Wrong decoded length.
    resp = client.post(
        "/submit",
        json=_int8_shard(0, 0, [1, 2, 3], 0.5, 10),
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "bad_gradient_length"

    # Zero sample count applies to int8 shards too.
    resp = client.post("/submit", json=_int8_shard(0, 0, [1, 1], 0.5, 0))
    assert resp.status_code == 422
    assert resp.json()["error"] == "bad_sample_count"


def test_float_only_step_still_supported(client: TestClient) -> None:
    # Backward compatibility: the original float path is unchanged.
    gradients = {i: [1.0, 1.0, 1.0, 1.0] for i in range(3)}
    counts = {i: 10 for i in range(3)}
    last = None
    for sub in _all_shards(0, gradients, counts):
        last = client.post("/submit", json=sub).json()
    assert last["status"] == "updated"
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(
        weights, np.array([1.0, 2.0, 3.0, 4.0]) - 0.1
    )
