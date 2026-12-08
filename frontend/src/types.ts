export interface AssessRequestPayload {
  ires_penetration_pct: number;
  load_scale: number;
  line_impedance_scale: number;
  ibr_output_scale: number;
  ibr_rated_mva?: number | null;
  tie_line_x_pu?: number | null;
  tie_line_xr?: number | null;
  scr_override?: number | null;
  control_mode: "GFL" | "HYB" | "GFM";
  pll_bw_hz: number;
  current_loop_bw_hz: number;
  delay_ms: number;
  gfm_virtual_inertia_s: number;
  gfm_virtual_damping_pu: number;
  gfm_virtual_x_pu: number;
  hybrid_gfm_share: number;
  syncon_mvar: number;
  syncon_xdpp_pu: number;
  syncon_h_s: number;
  syncon_d_pu: number;
  syncon_avr_pss: boolean;
  study_poi_name: string;
  disturbance_type: "ibr_step" | "three_phase_fault" | "load_step";
  weight_scheme: "fitted" | "equal" | "entropy" | "custom";
  custom_weights?: number[] | null;
  custom_bounds?: Record<string, { min: number; max: number }> | null;
  include_time_domain: boolean;
}

export interface EigenMode {
  sigma: number;
  omega: number;
  freq_hz: number;
  damping_ratio: number;
  dominant_states: string[];
  mode_label: string;
}

export interface AssessResponsePayload {
  operating_point: {
    poi_name: string;
    v_pu: number;
    p_ibr_mw: number;
    q_ibr_mvar: number;
    q_sc_mvar: number;
    rho_local: number;
    pf_converged: boolean;
  };
  raw_metrics: {
    afl_gva: number;
    scr: number;
    scr_eff: number;
    scr_eff_additive: number;
    wscr: number;
    v_pu: number;
    vsf: number;
    vlr: number;
    zeta_min: number;
    h2_norm: number | null;
    h2_is_finite: boolean;
    eta_imp: number;
    delta_scr: number;
    delta_zeta: number;
    delta_eta: number;
    delta_qsc_pu: number;
  };
  layers: Record<string, number>;
  asc_dgsi: number;
  asc_dgsi_equal: number;
  asc_dgsi_entropy: number;
  class_name: "Secure" | "Acceptable" | "Marginal" | "Critical";
  risk_level: string;
  security_gates: {
    voltage_ok: boolean;
    current_ok: boolean;
    eigenvalue_ok: boolean;
    nyquist_ok: boolean;
    scr_ok: boolean;
    delay_ok: boolean;
    all_passed: boolean;
    failed_checks: string[];
  };
  weakest_layer: string;
  recommended_action: string;
  class_action: string;
  what_if_patch: Record<string, unknown>;
  weights_used: number[];
  eigenvalues: EigenMode[];
  impedance: {
    freqs_hz: number[];
    bode_mag_db: number[];
    bode_phase_deg: number[];
    nyquist_real: number[];
    nyquist_imag: number[];
    sigma_min_vals: number[];
    eta_imp: number;
    nyquist_encirclements: number;
    nyquist_passed: boolean;
  };
  time_domain: {
    t_s: number[];
    v_pu: number[];
    freq_hz: number[];
    delta_pll_deg: number[];
    i_conv_pu: number[];
    max_v_dev_pu: number;
    settling_time_s: number;
    obs_damping: number;
    max_freq_dev_hz: number;
    diverged: boolean;
  } | null;
  runtime_s: number;
}
