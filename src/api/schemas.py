"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config_loader import load_system_config

_SYS_CFG = load_system_config()
_GFM_DEF = _SYS_CFG["ibr"]["gfm"]
_GFL_DEF = _SYS_CFG["ibr"]["gfl"]
_SC_DEF = _SYS_CFG["syncon"]


class AssessRequest(BaseModel):
    ires_penetration_pct: float = Field(default=50.0, ge=5.0, le=95.0)
    load_scale: float = Field(default=1.0, ge=0.6, le=1.35)
    line_impedance_scale: float = Field(default=1.0, ge=0.6, le=1.5)
    ibr_output_scale: float = Field(default=1.0, ge=0.5, le=1.4)
    ibr_rated_mva: float | None = Field(default=None, ge=200.0, le=2000.0)
    tie_line_x_pu: float | None = Field(default=None, ge=0.001, le=0.25)
    tie_line_xr: float | None = Field(default=None, ge=2.0, le=30.0)
    scr_override: float | None = Field(default=None, ge=0.5, le=15.0)

    control_mode: Literal["GFL", "HYB", "GFM"] = "GFL"
    pll_bw_hz: float = Field(default=float(_GFL_DEF["pll_bw_hz"]), ge=3.0, le=40.0)
    current_loop_bw_hz: float = Field(default=180.0, ge=50.0, le=500.0)
    delay_ms: float = Field(default=35.0, ge=1.0, le=250.0)
    gfm_virtual_inertia_s: float = Field(default=float(_GFM_DEF["virtual_inertia_s"]), ge=0.5, le=12.0)
    gfm_virtual_damping_pu: float = Field(default=float(_GFM_DEF["virtual_damping_pu"]), ge=0.05, le=2.5)
    gfm_virtual_x_pu: float = Field(default=float(_GFM_DEF["virtual_x_pu"]), ge=0.02, le=0.5)
    hybrid_gfm_share: float = Field(default=0.5, ge=0.05, le=0.95)

    syncon_mvar: float = Field(default=0.0, ge=0.0, le=500.0)
    syncon_xdpp_pu: float = Field(default=float(_SC_DEF["xdpp_pu"]), ge=0.08, le=0.4)
    syncon_h_s: float = Field(default=float(_SC_DEF["h_s"]), ge=0.5, le=5.0)
    syncon_d_pu: float = Field(default=float(_SC_DEF["d_pu"]), ge=0.5, le=6.0)
    syncon_avr_pss: bool = True

    study_poi_name: str = "POI_40"
    disturbance_type: Literal["ibr_step", "three_phase_fault", "load_step"] = "ibr_step"
    weight_scheme: Literal["fitted", "equal", "entropy", "custom"] = "fitted"
    custom_weights: list[float] | None = None
    custom_bounds: dict[str, dict[str, float]] | None = None
    include_time_domain: bool = True


class ScreenRequest(BaseModel):
    ires_penetration_pct: float = Field(default=75.0, ge=5.0, le=95.0)
    load_scale: float = Field(default=1.0, ge=0.6, le=1.35)
    line_impedance_scale: float = Field(default=1.0, ge=0.6, le=1.5)
    control_mode: Literal["GFL", "HYB", "GFM"] = "GFL"
    syncon_mvar: float = Field(default=0.0, ge=0.0, le=500.0)


class PlanRequest(BaseModel):
    base: AssessRequest = Field(default_factory=AssessRequest)
    lambda_c: float = Field(default=0.20, ge=0.0, le=2.0)


class AssessResponse(BaseModel):
    operating_point: dict[str, Any]
    raw_metrics: dict[str, Any]
    layers: dict[str, float]
    asc_dgsi: float
    asc_dgsi_equal: float
    asc_dgsi_entropy: float
    class_name: str
    risk_level: str
    security_gates: dict[str, Any]
    weakest_layer: str
    recommended_action: str
    class_action: str
    what_if_patch: dict[str, Any]
    weights_used: list[float]
    eigenvalues: list[dict[str, Any]]
    impedance: dict[str, Any]
    time_domain: dict[str, Any] | None
    runtime_s: float
