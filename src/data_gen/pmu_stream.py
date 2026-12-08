"""Synthetic PMU stream generator (30-60 Hz) for real-time monitoring mode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import ROOT_DIR

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def generate_pmu_stream(
    duration_s: float = 120.0,
    sample_rate_hz: float = 30.0,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate synthetic PMU telemetry with drift, disturbances, noise, and packet drops."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sample_rate_hz)
    t = np.arange(n_samples, dtype=float) / sample_rate_hz

    # Smoothly drifting operating trajectory (penetration ramps up, SynCon trips, GFM recovers)
    ires_pct = np.clip(35.0 + 0.62 * t - 15.0 * np.maximum(0.0, (t - 85.0) / 20.0), 25.0, 90.0)
    load_scale = 1.0 + 0.08 * np.sin(2.0 * np.pi * t / 75.0) + rng.normal(0.0, 0.005, n_samples)
    delay_ms = np.clip(25.0 + 0.85 * t + 30.0 * ((t > 55.0) & (t < 80.0)), 10.0, 150.0)
    syncon_mvar = np.where((t >= 65.0) & (t < 95.0), 250.0, 0.0)
    mode = np.where(t >= 80.0, "GFM", np.where(t >= 65.0, "HYB", "GFL"))

    # Inject stochastic disturbances (IBR gust / step events)
    dist_pulse = np.zeros(n_samples, dtype=float)
    for t_ev in (18.0, 42.0, 62.0, 92.0):
        mask = t >= t_ev
        dt_ev = t[mask] - t_ev
        dist_pulse[mask] += 0.045 * np.exp(-dt_ev / 1.5) * np.sin(2.0 * np.pi * 1.4 * dt_ev)

    v_poi_pu = 1.01 + 0.0012 * (ires_pct - 25.0) - 0.030 * (syncon_mvar > 0) + dist_pulse + rng.normal(0.0, 0.0015, n_samples)
    freq_hz = 60.0 - 0.055 * dist_pulse * 5.0 + rng.normal(0.0, 0.004, n_samples)
    p_ibr_mw = (350.0 + 3.75 * (ires_pct - 25.0)) * load_scale + rng.normal(0.0, 2.5, n_samples)

    # Occasional PMU data dropouts (~1.5% packet loss)
    packet_lost = rng.random(n_samples) < 0.015
    v_meas = np.where(packet_lost, np.nan, v_poi_pu)
    f_meas = np.where(packet_lost, np.nan, freq_hz)

    df = pd.DataFrame(
        {
            "t_s": t,
            "ires_penetration_pct": ires_pct,
            "load_scale": load_scale,
            "delay_ms": delay_ms,
            "syncon_mvar": syncon_mvar,
            "control_mode": mode,
            "v_poi_pu": v_meas,
            "freq_hz": f_meas,
            "p_ibr_mw": p_ibr_mw,
            "packet_lost": packet_lost,
        }
    )

    out = output_path or (PROCESSED_DIR / "pmu_stream.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
