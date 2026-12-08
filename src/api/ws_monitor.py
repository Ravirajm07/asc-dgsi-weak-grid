"""WebSocket live PMU monitoring stream (WS /ws/monitor) with injectable events and alarms."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.index.pipeline import assess_scenario
from src.network import ScenarioConfig

ws_router = APIRouter()


@ws_router.websocket("/ws/monitor")
async def ws_monitor(websocket: WebSocket) -> None:
    """Stream real-time PMU telemetry, live ASC-DGSI, 8 layers, and class-drop alarms."""
    await websocket.accept()
    rng = np.random.default_rng(101)

    state: dict[str, Any] = {
        "t_s": 0.0,
        "ires_penetration_pct": 45.0,
        "load_scale": 1.0,
        "delay_ms": 25.0,
        "syncon_mvar": 200.0,
        "control_mode": "GFL",
        "pll_bw_hz": 18.0,
        "paused": False,
    }
    prev_class = "Secure"

    try:
        while True:
            # Check for non-blocking client commands (injectable events)
            try:
                raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.05)
                cmd = json.loads(raw_msg)
                action = cmd.get("event")
                if action == "lose_sg":
                    state["ires_penetration_pct"] = min(90.0, state["ires_penetration_pct"] + 15.0)
                elif action == "raise_penetration":
                    state["ires_penetration_pct"] = min(90.0, state["ires_penetration_pct"] + 10.0)
                elif action == "add_delay":
                    state["delay_ms"] = min(150.0, state["delay_ms"] + 40.0)
                elif action == "trip_syncon":
                    state["syncon_mvar"] = 0.0
                elif action == "enable_gfm":
                    state["control_mode"] = "GFM"
                    state["syncon_mvar"] = max(200.0, state["syncon_mvar"])
                elif action == "reset":
                    state.update(
                        {
                            "ires_penetration_pct": 45.0,
                            "load_scale": 1.0,
                            "delay_ms": 25.0,
                            "syncon_mvar": 200.0,
                            "control_mode": "GFL",
                            "pll_bw_hz": 18.0,
                        }
                    )
                elif action == "toggle_pause":
                    state["paused"] = not state["paused"]
            except TimeoutError:
                pass

            if not state["paused"]:
                t = state["t_s"]
                # Gentle ambient PMU drift + stochastic noise + occasional packet drop flag
                load_inst = float(np.clip(state["load_scale"] + 0.03 * np.sin(0.2 * t) + rng.normal(0.0, 0.008), 0.85, 1.15))
                cfg = ScenarioConfig(
                    ires_penetration_pct=float(state["ires_penetration_pct"]),
                    load_scale=load_inst,
                    delay_ms=float(state["delay_ms"]),
                    syncon_mvar=float(state["syncon_mvar"]),
                    control_mode=state["control_mode"],
                    pll_bw_hz=float(state["pll_bw_hz"]),
                )
                out = assess_scenario(cfg, include_time_domain=False)

                packet_lost = bool(rng.random() < 0.02)
                v_pmu = None if packet_lost else float(out.raw_inputs.v_pu + rng.normal(0.0, 0.0012))
                f_pmu = None if packet_lost else float(60.0 + rng.normal(0.0, 0.006))

                # Raise alarm when class degrades from Acceptable/Secure into Marginal/Critical (Section 3.7 step 6)
                alarm = None
                if prev_class in ("Secure", "Acceptable") and out.class_name in ("Marginal", "Critical"):
                    alarm = {
                        "t_s": round(t, 1),
                        "severity": "CRITICAL" if out.class_name == "Critical" else "WARNING",
                        "message": f"Class dropped {prev_class} -> {out.class_name} (ASC-DGSI={out.asc_dgsi:.3f}, weakest={out.action.weakest_layer})",
                        "recommended_action": out.action.recommended_action,
                    }
                prev_class = out.class_name

                await websocket.send_json(
                    {
                        "t_s": round(t, 2),
                        "pmu": {
                            "v_pu": v_pmu,
                            "freq_hz": f_pmu,
                            "packet_lost": packet_lost,
                        },
                        "state": {k: v for k, v in state.items() if k != "t_s"},
                        "asc_dgsi": out.asc_dgsi,
                        "class_name": out.class_name,
                        "layers": out.layers.as_dict(),
                        "weakest_layer": out.action.weakest_layer,
                        "recommended_action": out.action.recommended_action,
                        "security_gates_passed": out.security_gates.all_passed,
                        "alarm": alarm,
                    }
                )
                state["t_s"] = t + 0.6

            await asyncio.sleep(0.55)
    except WebSocketDisconnect:
        return
