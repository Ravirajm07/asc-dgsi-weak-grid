"""API integration tests for FastAPI REST endpoints and WebSocket PMU monitor."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def test_health_and_assess_endpoint(client: TestClient) -> None:
    r0 = client.get("/api/health")
    assert r0.status_code == 200
    assert r0.json()["status"] == "ok"

    r1 = client.post(
        "/api/assess",
        json={
            "ires_penetration_pct": 90.0,
            "control_mode": "GFL",
            "syncon_mvar": 0.0,
            "pll_bw_hz": 20.0,
            "delay_ms": 45.0,
            "include_time_domain": False,
        },
    )
    assert r1.status_code == 200
    body = r1.json()
    assert 0.0 <= body["asc_dgsi"] <= 1.0
    assert body["class_name"] in ("Secure", "Acceptable", "Marginal", "Critical")
    assert len(body["layers"]) == 8
    assert body["layers"]["SCI"] == 0.0
    assert len(body["eigenvalues"]) >= 6
    assert len(body["impedance"]["freqs_hz"]) > 20
    assert body["runtime_s"] < 2.5


def test_screen_and_plan_endpoints(client: TestClient) -> None:
    r_scr = client.post("/api/screen", json={"ires_penetration_pct": 85.0})
    assert r_scr.status_code == 200
    scr_data = r_scr.json()
    assert len(scr_data["pois"]) >= 5
    assert len(scr_data["buses"]) == 40

    r_pln = client.post(
        "/api/plan",
        json={
            "base": {"ires_penetration_pct": 90.0, "control_mode": "GFL", "syncon_mvar": 0.0},
            "lambda_c": 0.15,
        },
    )
    assert r_pln.status_code == 200
    pln = r_pln.json()
    assert pln["recommended"]["asc_dgsi"] >= pln["baseline"]["asc_dgsi"]


def test_websocket_monitor_stream_and_event(client: TestClient) -> None:
    with client.websocket_connect("/ws/monitor") as ws:
        msg1 = ws.receive_json()
        assert "asc_dgsi" in msg1
        assert "layers" in msg1
        assert "pmu" in msg1
        ws.send_json({"event": "trip_syncon"})
        msg2 = ws.receive_json()
        assert "class_name" in msg2
