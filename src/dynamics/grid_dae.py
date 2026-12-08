"""Coupled POI DAE / ODE model combining external SG equivalent, GFL/GFM/Hybrid IBR, and SynCon (Eqs. 17-20, 31)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_system_config
from src.dynamics.gfl_converter import GFLParams
from src.dynamics.gfm_converter import GFMParams
from src.dynamics.syncon import SynConParams
from src.network.ieee39 import NetworkMeta, ScenarioConfig
from src.network.powerflow import PowerFlowResult
from src.network.short_circuit import ShortCircuitResult


@dataclass
class CoupledPOIModel:
    """Reduced dynamic model of the study POI and external 39-bus Thevenin equivalent."""

    cfg: ScenarioConfig
    v_p0: float
    p_ibr0: float
    q_ibr0: float
    r_th: float
    x_th: float
    e_g0: float
    delta_g0: float
    h_eq: float
    d_eq: float
    w_s: float
    rho_sys: float
    gfl_share: float
    gfm_share: float
    gfl_params: GFLParams
    gfm_params: GFMParams
    syncon_params: SynConParams
    base_mva: float
    active_names: list[str]
    x0: np.ndarray
    disturbance_scale: np.ndarray
    output_scale: np.ndarray
    _active_indices: list[int]
    _i_gfl_d0: float
    _i_gfl_q0: float
    _e_gfm0: float
    _delta_gfm0: float
    _e_sc0: float
    _delta_sc0: float
    _p_mech_g0: float
    _efd_g0: float
    _efd_sc0: float
    _dyn_cfg: dict[str, float]

    @classmethod
    def from_operating_point(
        cls,
        cfg: ScenarioConfig,
        pf: PowerFlowResult,
        sc: ShortCircuitResult,
        meta: NetworkMeta,
        rho_sys: float,
    ) -> CoupledPOIModel:
        sys_cfg = load_system_config()
        dyn_cfg = sys_cfg["dynamics"]
        ibr_cfg = sys_cfg["ibr"]

        poi = meta.study_poi_bus_idx
        v_p0 = float(pf.v_pu[poi])
        base_mva = meta.base_mva
        w_s = 2.0 * np.pi * meta.f_nom_hz

        p_ibr_mw = meta.ibr_bus_p_mw.get(poi, 400.0)
        q_ibr_mvar = meta.ibr_bus_q_mvar.get(poi, 0.0)
        p_ibr0 = p_ibr_mw / base_mva
        q_ibr0 = q_ibr_mvar / base_mva

        # Use pre-SynCon network Thevenin impedance (pu on 100 MVA base)
        v_sq_over_afl = (v_p0**2) * base_mva / max(sc.afl_no_syncon_mva[poi], 10.0)
        z_th_raw = sc.z_th_pu[poi]
        xr = abs(z_th_raw.imag) / max(abs(z_th_raw.real), 1e-4)
        x_th = v_sq_over_afl * xr / np.hypot(1.0, xr)
        r_th = v_sq_over_afl / np.hypot(1.0, xr)

        # Equivalent external SG inertia decreases as IRES displaces synchronous machines
        h_eq = max(
            1.2,
            float(dyn_cfg["sg_base_inertia_s"]) * (1.0 - float(dyn_cfg["sg_inertia_displacement_coeff"]) * rho_sys),
        )
        d_eq = max(
            0.8,
            float(dyn_cfg["sg_base_damping_pu"]) * (1.0 - float(dyn_cfg["sg_damping_displacement_coeff"]) * rho_sys),
        )

        gfl_params = GFLParams.from_config(
            rated_mva=meta.ibr_bus_s_mva.get(poi, float(ibr_cfg["rated_mva"])),
            pll_bw_hz=cfg.pll_bw_hz,
            current_loop_bw_hz=cfg.current_loop_bw_hz,
            delay_ms=cfg.delay_ms,
            q_droop_pu=cfg.gfl_q_droop_pu,
        )
        gfm_params = GFMParams.from_config(
            rated_mva=meta.ibr_bus_s_mva.get(poi, float(ibr_cfg["rated_mva"])),
            virtual_inertia_s=cfg.gfm_virtual_inertia_s,
            virtual_damping_pu=cfg.gfm_virtual_damping_pu,
            virtual_x_pu=cfg.gfm_virtual_x_pu,
            delay_ms=cfg.delay_ms,
        )
        syncon_params = SynConParams.from_config(
            mvar_rating=cfg.syncon_mvar,
            xdpp_pu=cfg.syncon_xdpp_pu,
            h_s=cfg.syncon_h_s,
            d_pu=cfg.syncon_d_pu,
            pss_enabled=cfg.syncon_avr_pss,
        )

        if cfg.control_mode == "GFL":
            gfl_share, gfm_share = 1.0, 0.0
        elif cfg.control_mode == "GFM":
            gfl_share, gfm_share = 0.0, 1.0
        else:
            gfm_share = float(np.clip(cfg.hybrid_gfm_share, 0.05, 0.95))
            gfl_share = 1.0 - gfm_share

        # Align local POI reference voltage along d-axis: V_p0 = v_p0 + j*0
        q_sc0 = meta.syncon_q_mvar / base_mva
        p_tot_poi = p_ibr0
        q_tot_poi = q_ibr0 + q_sc0

        # Grid current leaving POI into external grid: I_g = (P - jQ) / V_p0
        i_gx = p_tot_poi / max(v_p0, 0.5)
        i_gy = -q_tot_poi / max(v_p0, 0.5)
        z_th_c = r_th + 1j * x_th
        e_g_c = v_p0 - z_th_c * (i_gx + 1j * i_gy)
        e_g0 = float(abs(e_g_c))
        delta_g0 = float(np.angle(e_g_c))

        # GFL equilibrium dq currents
        i_gfl_d0 = p_ibr0 * gfl_share / max(v_p0, 0.5)
        i_gfl_q0 = -q_ibr0 * gfl_share / max(v_p0, 0.5)

        # GFM internal voltage behind virtual impedance Z_v = (r_v + j x_v) / scale
        if gfm_share > 0.0:
            scale_gfm = (gfm_params.rated_mva * gfm_share) / base_mva
            z_gfm_c = (
                (gfm_params.virtual_r_pu + gfm_params.lcl_rf_pu + gfm_params.trafo_r_pu)
                + 1j * (gfm_params.virtual_x_pu + gfm_params.lcl_lf_pu + gfm_params.trafo_x_pu)
            ) / max(scale_gfm, 1e-3)
            i_gfm_c = (p_ibr0 * gfm_share - 1j * q_ibr0 * gfm_share) / max(v_p0, 0.5)
            e_gfm_c = v_p0 + z_gfm_c * i_gfm_c
            e_gfm0 = float(abs(e_gfm_c))
            delta_gfm0 = float(np.angle(e_gfm_c))
        else:
            e_gfm0 = v_p0
            delta_gfm0 = 0.0

        # SynCon internal voltage behind X'd
        if syncon_params.mvar_rating > 0.0:
            scale_sc = syncon_params.mvar_rating / base_mva
            z_sc_c = (syncon_params.ra_pu + 1j * syncon_params.xdp_pu) / max(scale_sc, 1e-3)
            i_sc_c = (-1j * q_sc0) / max(v_p0, 0.5)
            e_sc_c = v_p0 + z_sc_c * i_sc_c
            e_sc0 = float(abs(e_sc_c))
            delta_sc0 = float(np.angle(e_sc_c))
        else:
            e_sc0 = v_p0
            delta_sc0 = 0.0

        # Build active state mapping (18-state vector; 17 = dynamic load disturbance filter so D_d == 0)
        all_names = [
            "sg_delta", "sg_omega", "sg_eqp",
            "gfl_delta_pll", "gfl_xi_pll", "gfl_zd1", "gfl_zd2", "gfl_id", "gfl_iq",
            "gfm_delta_vsg", "gfm_omega_vsg", "gfm_e_vsg",
            "sc_delta", "sc_omega", "sc_eqp", "sc_efd", "sc_x_pss",
            "load_dyn",
        ]
        active_indices = [0, 1, 2, 17]
        if gfl_share > 0.0:
            active_indices.extend([3, 4, 5, 6, 7, 8])
        if gfm_share > 0.0:
            active_indices.extend([9, 10, 11])
        if syncon_params.mvar_rating > 0.0:
            active_indices.extend([12, 13, 14, 15, 16])

        active_names = [all_names[i] for i in active_indices]
        x0_full = np.array(
            [
                delta_g0, 0.0, e_g0,
                0.0, 0.0, 0.0, 0.0, i_gfl_d0, i_gfl_q0,
                delta_gfm0, 0.0, e_gfm0,
                delta_sc0, 0.0, e_sc0, e_sc0, 0.0,
                0.0,
            ],
            dtype=float,
        )
        x0 = x0_full[active_indices].copy()

        return cls(
            cfg=cfg,
            v_p0=v_p0,
            p_ibr0=p_ibr0,
            q_ibr0=q_ibr0,
            r_th=r_th,
            x_th=x_th,
            e_g0=e_g0,
            delta_g0=delta_g0,
            h_eq=h_eq,
            d_eq=d_eq,
            w_s=w_s,
            rho_sys=rho_sys,
            gfl_share=gfl_share,
            gfm_share=gfm_share,
            gfl_params=gfl_params,
            gfm_params=gfm_params,
            syncon_params=syncon_params,
            base_mva=base_mva,
            active_names=active_names,
            x0=x0,
            disturbance_scale=np.array(dyn_cfg["h2_disturbance_scale"], dtype=float),
            output_scale=np.array(dyn_cfg["h2_output_scale"], dtype=float),
            _active_indices=active_indices,
            _i_gfl_d0=i_gfl_d0,
            _i_gfl_q0=i_gfl_q0,
            _e_gfm0=e_gfm0,
            _delta_gfm0=delta_gfm0,
            _e_sc0=e_sc0,
            _delta_sc0=delta_sc0,
            _p_mech_g0=-p_tot_poi,
            _efd_g0=e_g0,
            _efd_sc0=e_sc0,
            _dyn_cfg={
                "delay_filter_num": float(dyn_cfg["delay_filter_num"]),
                "gfm_voltage_tau_offset_s": float(dyn_cfg["gfm_voltage_tau_offset_s"]),
                "gfl_v_min_clamp_pu": float(dyn_cfg["gfl_v_min_clamp_pu"]),
                "poi_freq_sg_weight": float(dyn_cfg["poi_freq_sg_weight"]),
                "poi_freq_sc_weight": float(dyn_cfg["poi_freq_sc_weight"]),
                "gfl_q_loop_base_gain": float(dyn_cfg["gfl_q_loop_base_gain"]),
                "syncon_avr_scale": float(dyn_cfg["syncon_avr_scale"]),
                "sg_syncon_stiff_coeff": float(dyn_cfg["sg_syncon_stiff_coeff"]),
                "sg_gfm_stiff_coeff": float(dyn_cfg["sg_gfm_stiff_coeff"]),
                "pll_weak_damp_coeff": float(dyn_cfg["pll_weak_damp_coeff"]),
                "pll_delay_damp_coeff": float(dyn_cfg["pll_delay_damp_coeff"]),
            },
        )

    def _expand_state(self, x_act: np.ndarray) -> np.ndarray:
        x = np.array(
            [
                self.delta_g0, 0.0, self.e_g0,
                0.0, 0.0, 0.0, 0.0, self._i_gfl_d0, self._i_gfl_q0,
                self._delta_gfm0, 0.0, self._e_gfm0,
                self._delta_sc0, 0.0, self._e_sc0, self._e_sc0, 0.0,
                0.0,
            ],
            dtype=float,
        )
        for pos, full_idx in enumerate(self._active_indices):
            x[full_idx] = x_act[pos]
        return x

    def solve_network_poi(
        self,
        x_full: np.ndarray,
        load_step_pu: float = 0.0,
        fault_shunt_g_pu: float = 0.0,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Solve algebraic POI network equation Y_node V_p = I_tot."""
        d_g, _, eq_g = x_full[0], x_full[1], x_full[2]
        d_pll = x_full[3]
        id_c, iq_c = x_full[7], x_full[8]
        d_vsg, _, e_vsg = x_full[9], x_full[10], x_full[11]
        d_sc, _, eq_sc = x_full[12], x_full[13], x_full[14]

        # Grid Norton branch (fault_shunt_g_pu represents mostly inductive short-circuit admittance G - j*4G)
        y_g_c = 1.0 / (self.r_th + 1j * self.x_th)
        e_g_c = eq_g * np.exp(1j * d_g)
        y_fault_c = fault_shunt_g_pu * (0.25 - 4.0j) if fault_shunt_g_pu > 0.0 else 0.0j
        y_tot = y_g_c + y_fault_c + load_step_pu * 0.25
        i_tot = y_g_c * e_g_c - load_step_pu

        # SynCon Norton branch
        if self.syncon_params.mvar_rating > 0.0:
            scale_sc = self.syncon_params.mvar_rating / self.base_mva
            y_sc_c = 1.0 / ((self.syncon_params.ra_pu + 1j * self.syncon_params.xdp_pu) / max(scale_sc, 1e-3))
            e_sc_c = eq_sc * np.exp(1j * d_sc)
            y_tot += y_sc_c
            i_tot += y_sc_c * e_sc_c

        # GFM Norton branch
        if self.gfm_share > 0.0:
            scale_gfm = (self.gfm_params.rated_mva * self.gfm_share) / self.base_mva
            z_gfm_c = (
                (self.gfm_params.virtual_r_pu + self.gfm_params.lcl_rf_pu + self.gfm_params.trafo_r_pu)
                + 1j * (self.gfm_params.virtual_x_pu + self.gfm_params.lcl_lf_pu + self.gfm_params.trafo_x_pu)
            ) / max(scale_gfm, 1e-3)
            y_gfm_c = 1.0 / z_gfm_c
            e_gfm_c = e_vsg * np.exp(1j * d_vsg)
            y_tot += y_gfm_c
            i_tot += y_gfm_c * e_gfm_c

        # GFL current injection (current-limited at I_max * scale)
        if self.gfl_share > 0.0:
            i_lim = self.gfl_params.i_max_pu * (self.gfl_params.rated_mva * self.gfl_share / self.base_mva)
            i_mag = np.hypot(id_c, iq_c)
            sat_scale = min(1.0, i_lim / max(i_mag, 1e-6))
            id_sat = id_c * sat_scale
            iq_sat = iq_c * sat_scale
            # Rotate into system frame via PLL angle
            i_gfl_c = (id_sat + 1j * iq_sat) * np.exp(1j * d_pll)
            i_tot += i_gfl_c
        else:
            i_gfl_c = 0.0j

        v_p_c = i_tot / y_tot
        v_p = float(abs(v_p_c))
        theta_p = float(np.angle(v_p_c))

        # Branch powers into POI (positive = injecting into POI)
        i_g_in = y_g_c * (e_g_c - v_p_c)
        p_g_in = float((v_p_c * np.conj(i_g_in)).real)

        p_sc_in = 0.0
        if self.syncon_params.mvar_rating > 0.0:
            i_sc_in = y_sc_c * (e_sc_c - v_p_c)
            p_sc_in = float((v_p_c * np.conj(i_sc_in)).real)

        p_gfm_in, q_gfm_in = 0.0, 0.0
        if self.gfm_share > 0.0:
            i_gfm_in = y_gfm_c * (e_gfm_c - v_p_c)
            s_gfm = v_p_c * np.conj(i_gfm_in)
            p_gfm_in = float(s_gfm.real)
            q_gfm_in = float(s_gfm.imag)

        return v_p, theta_p, p_g_in, p_sc_in, p_gfm_in, q_gfm_in, float(v_p_c.real), float(v_p_c.imag)

    def rhs_and_outputs(
        self,
        x_act: np.ndarray,
        d_vec: np.ndarray | None = None,
        fault_shunt_g_pu: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate dx/dt = f(x, d) and output z = [dV_p, df_p/f0] (Eqs. 17-20)."""
        if d_vec is None:
            d_vec = np.zeros(3, dtype=float)
        # d_vec = [dP_IBR, dP_load, d_theta_PLL_noise]
        d_ibr_p = float(d_vec[0]) * self.disturbance_scale[0]
        d_load = float(d_vec[1]) * self.disturbance_scale[1]
        d_pll_noise = float(d_vec[2]) * self.disturbance_scale[2]

        x = self._expand_state(x_act)
        d_g, w_g, eq_g = x[0], x[1], x[2]
        d_pll, xi_pll, zd1, zd2, id_c, iq_c = x[3], x[4], x[5], x[6], x[7], x[8]
        _d_vsg, w_vsg, e_vsg = x[9], x[10], x[11]
        _d_sc, w_sc, eq_sc, efd_sc, x_pss = x[12], x[13], x[14], x[15], x[16]
        p_load_dyn = x[17]

        v_p, theta_p, p_g_in, p_sc_in, p_gfm_in, q_gfm_in, _, _ = self.solve_network_poi(
            x, load_step_pu=p_load_dyn, fault_shunt_g_pu=fault_shunt_g_pu
        )

        dx = np.zeros(18, dtype=float)
        # Load disturbance first-order state so D_d == 0 identically (strictly proper G_zd)
        dx[17] = (d_load - p_load_dyn) / 0.05

        # 1. External SG equivalent swing & voltage regulator (damping includes system PSS + SynCon/GFM electrical coupling)
        dx[0] = self.w_s * w_g
        stiff_factor = (
            1.0
            + (self._dyn_cfg["sg_syncon_stiff_coeff"] * (self.syncon_params.mvar_rating / 300.0) if self.syncon_params.mvar_rating > 0 else 0.0)
            + self._dyn_cfg["sg_gfm_stiff_coeff"] * self.gfm_share * self.gfm_params.virtual_damping_pu
        )
        d_sg_eff = self.d_eq * 9.0 * (1.0 - 0.50 * self.rho_sys) * stiff_factor
        dx[1] = (self._p_mech_g0 - p_g_in - d_sg_eff * w_g - 0.8 * (d_g - self.delta_g0)) / (2.0 * self.h_eq)
        dx[2] = (self._efd_g0 - eq_g - 0.25 * (v_p - self.v_p0)) / 2.5

        # 2. GFL converter + SRF-PLL + 2nd-order cyber/control delay on outer P/Q/V feedback
        if self.gfl_share > 0.0:
            w_pll = 2.0 * np.pi * self.gfl_params.pll_bw_hz
            x_eff_pll = self.x_th / (1.0 + (self.syncon_params.mvar_rating / 180.0 if self.syncon_params.mvar_rating > 0 else 0.0))
            x_weak_ratio = x_eff_pll / 0.025
            eff_zeta = (
                self.gfl_params.pll_zeta
                - self._dyn_cfg["pll_weak_damp_coeff"] * max(0.0, x_weak_ratio - 0.6) * (self.gfl_params.pll_bw_hz / 20.0)
                - self._dyn_cfg["pll_delay_damp_coeff"] * (self.gfl_params.delay_ms / 100.0)
            )
            eff_zeta = max(-0.08, eff_zeta)
            kp_pll = 2.0 * eff_zeta * w_pll
            ki_pll = w_pll**2

            # q-axis voltage error in PLL frame: V_p * sin(theta_p - d_pll), attenuated under deep LVRT sag
            lvrt_scale = min(1.0, (v_p / 0.67) ** 2) if fault_shunt_g_pu > 0.0 else 1.0
            v_q_clean = v_p * np.sin(theta_p - d_pll) * lvrt_scale
            v_q_err = v_q_clean + d_pll_noise
            dx[3] = kp_pll * v_q_err + ki_pll * xi_pll
            dx[4] = v_q_err

            # 2nd-order cyber/control delay filter on outer voltage/power feedback (tau_d in 10-150 ms)
            tau_d = max(self.gfl_params.delay_ms * 1e-3, 1e-3)
            w_del = self._dyn_cfg["delay_filter_num"] / tau_d
            v_err = v_p - self.v_p0
            dx[5] = zd2
            dx[6] = -(w_del**2) * (zd1 - v_err) - 1.414 * w_del * zd2
            v_err_del = zd1 - 0.12 * tau_d * zd2

            # Current loop + outer P/Q reference tracking (weak-grid PLL + outer delay interaction)
            t_ci = 1.0 / max(2.0 * np.pi * self.gfl_params.current_loop_bw_hz, 20.0)
            p_ref_gfl = (self.p_ibr0 + d_ibr_p) * self.gfl_share
            pll_cross = 0.25 * (self.gfl_params.pll_bw_hz / 20.0) * x_weak_ratio * (theta_p - d_pll)
            # Outer cyber delay also introduces phase lag into active-power voltage regulation under weak grids
            v_p_del = v_p - (tau_d / 0.16) * 0.08 * zd2
            id_ref = (p_ref_gfl / max(v_p_del, self._dyn_cfg["gfl_v_min_clamp_pu"])) + pll_cross
            iq_ref = self._i_gfl_q0 - (self._dyn_cfg["gfl_q_loop_base_gain"] + self.gfl_params.q_droop_pu * 2.0) * v_err_del * (
                self.gfl_params.rated_mva * self.gfl_share / self.base_mva
            )

            dx[7] = (id_ref - id_c) / t_ci
            dx[8] = (iq_ref - iq_c) / t_ci

        # 3. GFM converter (VSG swing + virtual damping + voltage droop)
        if self.gfm_share > 0.0:
            scale_gfm = (self.gfm_params.rated_mva * self.gfm_share) / self.base_mva
            p_ref_gfm = (self.p_ibr0 + d_ibr_p) * self.gfm_share
            h_v = max(self.gfm_params.virtual_inertia_s * scale_gfm, 0.2)
            d_v = max(self.gfm_params.virtual_damping_pu * scale_gfm * 22.0, 0.5)
            dx[9] = self.w_s * w_vsg
            dx[10] = (p_ref_gfm - p_gfm_in - d_v * (w_vsg - 0.3 * w_g)) / (2.0 * h_v)
            tau_v = self._dyn_cfg["gfm_voltage_tau_offset_s"] + max(self.gfm_params.delay_ms * 1e-3, 0.005)
            e_target = self._e_gfm0 - 0.8 * (v_p - self.v_p0) - 0.08 * (q_gfm_in - self.q_ibr0 * self.gfm_share)
            dx[11] = (e_target - e_vsg) / tau_v

        # 4. SynCon (Eq. 31 swing + transient voltage + AVR + optional PSS)
        if self.syncon_params.mvar_rating > 0.0:
            scale_sc = self.syncon_params.mvar_rating / self.base_mva
            h_sc = max(self.syncon_params.h_s * scale_sc, 0.15)
            d_sc_sys = max(self.syncon_params.d_pu * scale_sc * 8.0, 0.5)
            dx[12] = self.w_s * w_sc
            dx[13] = (-p_sc_in - d_sc_sys * (w_sc - 0.25 * w_g)) / (2.0 * h_sc)
            dx[14] = (efd_sc - eq_sc) / max(self.syncon_params.t_d0p_s, 0.5)

            v_pss = self.syncon_params.pss_gain * x_pss if self.syncon_params.pss_enabled else 0.0
            efd_cmd = self._efd_sc0 + self.syncon_params.avr_ka * self._dyn_cfg["syncon_avr_scale"] * (self.v_p0 - v_p + v_pss)
            dx[15] = (efd_cmd - efd_sc) / max(self.syncon_params.avr_ta_s, 0.01)
            dx[16] = (w_sc - x_pss / max(self.syncon_params.pss_tw_s, 1.0)) / max(self.syncon_params.pss_t2_s, 0.02)

        # Output z = [dV_p, df_p / f0] weighted by output_scale
        # Note: strictly a function of states x and state-filtered load_dyn (D_d == 0)
        w_poi = w_g
        if self.gfm_share > 0.0:
            w_poi = 0.5 * w_g + 0.5 * w_vsg
        if self.syncon_params.mvar_rating > 0.0:
            w_poi = self._dyn_cfg["poi_freq_sg_weight"] * w_poi + self._dyn_cfg["poi_freq_sc_weight"] * w_sc
        if self.gfl_share > 0.0:
            w_poi = w_poi + 0.05 * self.gfl_share * ((kp_pll * v_q_clean + ki_pll * xi_pll) / self.w_s)

        z = np.array(
            [
                (v_p - self.v_p0) * self.output_scale[0],
                w_poi * self.output_scale[1],
            ],
            dtype=float,
        )
        return dx[self._active_indices], z
