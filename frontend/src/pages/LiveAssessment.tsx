import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, CheckCircle2, Sparkles } from "lucide-react";
import { postAssess } from "../api";
import { GaugeCard } from "../components/GaugeCard";
import { PlotlyChart } from "../components/PlotlyChart";
import type { AssessRequestPayload, AssessResponsePayload } from "../types";

const LAYER_ORDER = ["AFLI", "VSI", "DSI", "HSI", "ISI", "SCI", "CSI", "RPI"];

interface Props {
  dark: boolean;
  initialPoi?: string;
}

export function LiveAssessment({ dark, initialPoi = "POI_40" }: Props) {
  const [req, setReq] = useState<AssessRequestPayload>({
    ires_penetration_pct: 75,
    load_scale: 1.0,
    line_impedance_scale: 1.0,
    ibr_output_scale: 1.0,
    ibr_rated_mva: 800,
    scr_override: null,
    control_mode: "GFL",
    pll_bw_hz: 20,
    current_loop_bw_hz: 180,
    delay_ms: 40,
    gfm_virtual_inertia_s: 4.0,
    gfm_virtual_damping_pu: 0.85,
    gfm_virtual_x_pu: 0.14,
    hybrid_gfm_share: 0.5,
    syncon_mvar: 0,
    syncon_xdpp_pu: 0.16,
    syncon_h_s: 1.8,
    syncon_d_pu: 2.2,
    syncon_avr_pss: true,
    study_poi_name: initialPoi,
    disturbance_type: "ibr_step",
    weight_scheme: "fitted",
    custom_weights: [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125],
    include_time_domain: true,
  });

  const [useScrOverride, setUseScrOverride] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [data, setData] = useState<AssessResponsePayload | null>(null);
  const [whatIfBefore, setWhatIfBefore] = useState<AssessResponsePayload | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setReq((prev) => ({ ...prev, study_poi_name: initialPoi }));
  }, [initialPoi]);

  useEffect(() => {
    let cancelled = false;
    const handle = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await postAssess(req);
        if (!cancelled) setData(res);
      } catch (err) {
        console.error(err);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(handle);
    };
  }, [req]);

  const cardCls = dark
    ? "bg-slate-900/90 border-slate-800"
    : "bg-white border-slate-200 shadow-sm";

  const layerChartData = useMemo(() => {
    if (!data) return [];
    return LAYER_ORDER.map((k) => ({ layer: k, score: Number((data.layers[k] ?? 0).toFixed(3)) }));
  }, [data]);

  const bodeData = useMemo(() => {
    if (!data) return [];
    return data.impedance.freqs_hz.map((f, idx) => ({
      freq: Number(f.toFixed(2)),
      mag_db: Number(data.impedance.bode_mag_db[idx].toFixed(2)),
      phase_deg: Number(data.impedance.bode_phase_deg[idx].toFixed(1)),
    }));
  }, [data]);

  const tdData = useMemo(() => {
    if (!data?.time_domain) return [];
    const td = data.time_domain;
    return td.t_s
      .filter((_, idx) => idx % 2 === 0)
      .map((t, j) => {
        const idx = j * 2;
        return {
          t: Number(t.toFixed(2)),
          v_pu: Number(td.v_pu[idx].toFixed(4)),
          freq_hz: Number(td.freq_hz[idx].toFixed(4)),
        };
      });
  }, [data]);

  const updateWeight = (idx: number, val: number) => {
    const cur = [...(req.custom_weights || Array(8).fill(0.125))];
    cur[idx] = Math.max(0, val);
    const s = cur.reduce((a, b) => a + b, 0) || 1;
    setReq((prev) => ({
      ...prev,
      weight_scheme: "custom",
      custom_weights: cur.map((v) => Number((v / s).toFixed(4))),
    }));
  };

  const applyWhatIf = () => {
    if (!data) return;
    setWhatIfBefore(data);
    const patch = data.what_if_patch || {};
    setReq((prev) => ({
      ...prev,
      syncon_mvar: patch.syncon_mvar_delta
        ? Math.min(350, prev.syncon_mvar + Number(patch.syncon_mvar_delta))
        : prev.syncon_mvar,
      control_mode: (patch.control_mode as "GFL" | "HYB" | "GFM") || prev.control_mode,
      pll_bw_hz: patch.pll_bw_hz_target ? Number(patch.pll_bw_hz_target) : prev.pll_bw_hz,
      delay_ms: patch.delay_ms_target ? Number(patch.delay_ms_target) : prev.delay_ms,
      gfm_virtual_damping_pu: patch.gfm_virtual_damping_delta
        ? Math.min(1.2, prev.gfm_virtual_damping_pu + Number(patch.gfm_virtual_damping_delta))
        : prev.gfm_virtual_damping_pu,
      gfm_virtual_x_pu: patch.gfm_virtual_x_delta
        ? Math.min(0.3, prev.gfm_virtual_x_pu + Number(patch.gfm_virtual_x_delta))
        : prev.gfm_virtual_x_pu,
      ires_penetration_pct: patch.penetration_delta_pct
        ? Math.max(25, prev.ires_penetration_pct + Number(patch.penetration_delta_pct))
        : prev.ires_penetration_pct,
    }));
  };

  const eigPlotData = useMemo(() => {
    if (!data) return [];
    const sigmas = data.eigenvalues.map((e) => e.sigma);
    const omegas = data.eigenvalues.map((e) => e.omega);
    const texts = data.eigenvalues.map(
      (e) =>
        `${e.mode_label}<br>λ = ${e.sigma.toFixed(3)} ${e.omega >= 0 ? "+" : ""}${e.omega.toFixed(3)}j<br>ζ = ${(
          e.damping_ratio * 100
        ).toFixed(2)}%<br>States: ${e.dominant_states.join(", ")}`
    );
    // Damping rays zeta = 0.03, 0.05, 0.10
    const maxOm = Math.max(20, ...omegas.map((o) => Math.abs(o))) * 1.15;
    const rays: Plotly.Data[] = [0.03, 0.05, 0.1].map((z) => {
      const sEnd = -(z / Math.sqrt(1 - z * z)) * maxOm;
      return {
        x: [sEnd, 0, sEnd],
        y: [maxOm, 0, -maxOm],
        mode: "lines",
        line: { dash: "dot", width: 1, color: "#64748b" },
        name: `ζ=${(z * 100).toFixed(0)}%`,
        hoverinfo: "skip",
      };
    });
    return [
      ...rays,
      {
        x: sigmas,
        y: omegas,
        text: texts,
        hoverinfo: "text",
        mode: "markers",
        marker: {
          size: 9,
          color: data.eigenvalues.map((e) => (e.sigma >= 0 ? "#ef4444" : e.damping_ratio < 0.05 ? "#f59e0b" : "#10b981")),
        },
        name: "Modes",
      },
    ] as Plotly.Data[];
  }, [data]);

  const nyquistPlotData = useMemo(() => {
    if (!data) return [];
    return [
      {
        x: data.impedance.nyquist_real,
        y: data.impedance.nyquist_imag,
        mode: "lines",
        line: { color: "#0ea5e9", width: 2.2 },
        name: "L_p(jω)",
      },
      {
        x: [-1],
        y: [0],
        mode: "markers",
        marker: { color: "#ef4444", size: 10, symbol: "x" },
        name: "Critical (-1, j0)",
      },
    ] as Plotly.Data[];
  }, [data]);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
      {/* Left control panel */}
      <aside className={`xl:col-span-4 rounded-xl border p-4 space-y-4 h-fit ${cardCls}`}>
        <div className="flex items-center justify-between">
          <h2 className="font-semibold text-sm uppercase tracking-wider text-sky-400">
            Grid & Converter Controls
          </h2>
          {loading && <span className="text-xs text-amber-400 animate-pulse">Computing...</span>}
        </div>

        {/* Network / Penetration */}
        <div className="space-y-2.5 text-xs">
          <div>
            <div className="flex justify-between mb-1">
              <label htmlFor="penetration-slider">IRES Penetration (%)</label>
              <span className="font-mono font-semibold">{req.ires_penetration_pct}%</span>
            </div>
            <input
              id="penetration-slider"
              data-testid="penetration-slider"
              type="range"
              min={25}
              max={90}
              step={1}
              value={req.ires_penetration_pct}
              onChange={(e) => setReq({ ...req, ires_penetration_pct: Number(e.target.value) })}
              className="w-full accent-sky-500"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex justify-between mb-1">
                <label>Load Scale</label>
                <span className="font-mono">{req.load_scale.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.85}
                max={1.15}
                step={0.01}
                value={req.load_scale}
                onChange={(e) => setReq({ ...req, load_scale: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <label>Line Z Scale</label>
                <span className="font-mono">{req.line_impedance_scale.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.9}
                max={1.1}
                step={0.01}
                value={req.line_impedance_scale}
                onChange={(e) => setReq({ ...req, line_impedance_scale: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex justify-between mb-1">
                <label>IBR Rating (MVA)</label>
                <span className="font-mono">{req.ibr_rated_mva}</span>
              </div>
              <input
                type="range"
                min={600}
                max={1100}
                step={25}
                value={req.ibr_rated_mva || 800}
                onChange={(e) => setReq({ ...req, ibr_rated_mva: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
            </div>
            <div>
              <label className="flex items-center gap-1.5 mb-1">
                <input
                  type="checkbox"
                  checked={useScrOverride}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setUseScrOverride(checked);
                    setReq({ ...req, scr_override: checked ? 2.2 : null });
                  }}
                />
                <span>SCR Override</span>
              </label>
              <input
                type="range"
                min={1.2}
                max={8.0}
                step={0.1}
                disabled={!useScrOverride}
                value={req.scr_override ?? 2.2}
                onChange={(e) => setReq({ ...req, scr_override: Number(e.target.value) })}
                className="w-full accent-sky-500 disabled:opacity-40"
              />
            </div>
          </div>
        </div>

        {/* Converter Control */}
        <div className="border-t border-slate-700/40 pt-3 space-y-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span>Control Mode</span>
            <div className="flex gap-1">
              {(["GFL", "HYB", "GFM"] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setReq({ ...req, control_mode: m })}
                  className={`px-2.5 py-1 rounded text-xs font-semibold ${
                    req.control_mode === m
                      ? "bg-sky-600 text-white"
                      : dark
                      ? "bg-slate-800 text-slate-300"
                      : "bg-slate-100 text-slate-700"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex justify-between mb-1">
                <label>PLL BW (Hz)</label>
                <span className="font-mono">{req.pll_bw_hz}</span>
              </div>
              <input
                type="range"
                min={5}
                max={25}
                step={1}
                value={req.pll_bw_hz}
                onChange={(e) => setReq({ ...req, pll_bw_hz: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <label>Cyber Delay (ms)</label>
                <span className="font-mono">{req.delay_ms}</span>
              </div>
              <input
                type="range"
                min={10}
                max={150}
                step={5}
                value={req.delay_ms}
                onChange={(e) => setReq({ ...req, delay_ms: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex justify-between mb-1">
                <label>GFM Inertia H_v (s)</label>
                <span className="font-mono">{req.gfm_virtual_inertia_s.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1.0}
                max={8.0}
                step={0.5}
                value={req.gfm_virtual_inertia_s}
                onChange={(e) => setReq({ ...req, gfm_virtual_inertia_s: Number(e.target.value) })}
                className="w-full accent-emerald-500"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <label>GFM Damping (pu)</label>
                <span className="font-mono">{req.gfm_virtual_damping_pu.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={1.2}
                step={0.05}
                value={req.gfm_virtual_damping_pu}
                onChange={(e) => setReq({ ...req, gfm_virtual_damping_pu: Number(e.target.value) })}
                className="w-full accent-emerald-500"
              />
            </div>
          </div>
        </div>

        {/* SynCon & Disturbance */}
        <div className="border-t border-slate-700/40 pt-3 space-y-2.5 text-xs">
          <div>
            <div className="flex justify-between mb-1">
              <label>SynCon Size (Mvar)</label>
              <span className="font-mono font-semibold">{req.syncon_mvar} Mvar</span>
            </div>
            <input
              type="range"
              min={0}
              max={350}
              step={25}
              value={req.syncon_mvar}
              onChange={(e) => setReq({ ...req, syncon_mvar: Number(e.target.value) })}
              className="w-full accent-violet-500"
            />
          </div>

          <div className="grid grid-cols-2 gap-3 items-center">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={req.syncon_avr_pss}
                onChange={(e) => setReq({ ...req, syncon_avr_pss: e.target.checked })}
              />
              <span>SynCon AVR + PSS</span>
            </label>
            <select
              value={req.disturbance_type}
              onChange={(e) =>
                setReq({ ...req, disturbance_type: e.target.value as AssessRequestPayload["disturbance_type"] })
              }
              className={`rounded px-2 py-1 border text-xs ${
                dark ? "bg-slate-800 border-slate-700" : "bg-slate-50 border-slate-300"
              }`}
            >
              <option value="ibr_step">Disturbance: IBR Step</option>
              <option value="three_phase_fault">Disturbance: 3-Ph Fault</option>
              <option value="load_step">Disturbance: Load Step</option>
            </select>
          </div>
        </div>

        {/* Advanced weights */}
        <div className="border-t border-slate-700/40 pt-2 text-xs">
          <button
            onClick={() => setShowAdvanced(!showAdvanced)}
            className="text-sky-400 hover:underline font-medium"
          >
            {showAdvanced ? "Hide" : "Show"} Advanced Weights
          </button>
          {showAdvanced && (
            <div className="mt-2 space-y-2">
              <div className="flex gap-1">
                {(["fitted", "equal", "entropy", "custom"] as const).map((ws) => (
                  <button
                    key={ws}
                    onClick={() => setReq({ ...req, weight_scheme: ws })}
                    className={`px-2 py-1 rounded capitalize ${
                      req.weight_scheme === ws ? "bg-sky-600 text-white" : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {ws}
                  </button>
                ))}
              </div>
              {LAYER_ORDER.map((ln, idx) => (
                <div key={ln} className="flex items-center gap-2">
                  <span className="w-10 font-mono">{ln}</span>
                  <input
                    type="range"
                    min={0}
                    max={0.4}
                    step={0.01}
                    value={(data?.weights_used || req.custom_weights || [])[idx] ?? 0.125}
                    onChange={(e) => updateWeight(idx, Number(e.target.value))}
                    className="flex-1 accent-sky-500"
                  />
                  <span className="w-12 text-right font-mono">
                    {(((data?.weights_used || req.custom_weights || [])[idx] ?? 0.125) * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>

      {/* Right visualization dashboard */}
      <section className="xl:col-span-8 space-y-4">
        {data && (
          <>
            {/* Top row: Gauge + Metric cards + Security Gates */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-4">
                <GaugeCard
                  score={data.asc_dgsi}
                  classNameStr={data.class_name}
                  riskLevel={data.risk_level}
                  dark={dark}
                />
              </div>

              <div className={`lg:col-span-8 rounded-xl border p-4 flex flex-col justify-between ${cardCls}`}>
                <div className="grid grid-cols-4 gap-2.5 text-center">
                  {[
                    { k: "AFL", v: `${data.raw_metrics.afl_gva.toFixed(2)} GVA` },
                    { k: "SCR_eff", v: data.raw_metrics.scr_eff.toFixed(2) },
                    { k: "|V_p|", v: `${data.raw_metrics.v_pu.toFixed(3)} pu` },
                    { k: "VSF", v: `${data.raw_metrics.vsf.toFixed(3)}` },
                    { k: "ζ_min", v: data.raw_metrics.zeta_min.toFixed(4) },
                    { k: "‖G_zd‖₂", v: data.raw_metrics.h2_norm !== null ? data.raw_metrics.h2_norm.toFixed(2) : "∞" },
                    { k: "η_imp", v: data.raw_metrics.eta_imp.toFixed(3) },
                    { k: "Runtime", v: `${(data.runtime_s * 1000).toFixed(0)} ms` },
                  ].map((m) => (
                    <div
                      key={m.k}
                      className={`rounded-lg p-2 ${dark ? "bg-slate-800/70" : "bg-slate-50"}`}
                    >
                      <div className="text-[11px] text-slate-400">{m.k}</div>
                      <div className="text-sm font-bold font-mono">{m.v}</div>
                    </div>
                  ))}
                </div>

                {/* Security Gate Badges */}
                <div className="mt-3 flex flex-wrap gap-1.5 items-center">
                  <span className="text-xs font-semibold text-slate-400 mr-1">Security Gates:</span>
                  {[
                    { label: "Voltage", ok: data.security_gates.voltage_ok },
                    { label: "Current", ok: data.security_gates.current_ok },
                    { label: "Eigenvalue", ok: data.security_gates.eigenvalue_ok },
                    { label: "Nyquist", ok: data.security_gates.nyquist_ok },
                    { label: "SCR", ok: data.security_gates.scr_ok },
                  ].map((g) => (
                    <span
                      key={g.label}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        g.ok ? "bg-emerald-500/15 text-emerald-400" : "bg-red-500/15 text-red-400"
                      }`}
                    >
                      {g.ok ? <CheckCircle2 className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
                      {g.label}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            {/* Weakest Layer Diagnosis + What-If Mitigation */}
            <div className={`rounded-xl border p-4 flex flex-wrap items-center justify-between gap-3 ${cardCls}`}>
              <div className="space-y-0.5">
                <div className="text-xs text-slate-400">
                  Weakest Operational Layer:{" "}
                  <span className="font-bold text-amber-400">{data.weakest_layer}</span> (
                  {(data.layers[data.weakest_layer] ?? 0).toFixed(3)})
                </div>
                <div className="text-sm font-medium">{data.recommended_action}</div>
                {whatIfBefore && (
                  <div className="text-xs text-emerald-400">
                    What-If Result: {whatIfBefore.asc_dgsi.toFixed(3)} ({whatIfBefore.class_name}) →{" "}
                    {data.asc_dgsi.toFixed(3)} ({data.class_name})
                  </div>
                )}
              </div>
              <button
                onClick={applyWhatIf}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Apply Recommended Action (What-If)
              </button>
            </div>

            {/* 8-Layer Radar & Bar */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className={`rounded-xl border p-4 ${cardCls}`}>
                <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
                  Eight-Layer Diagnostic Radar
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <RadarChart data={layerChartData}>
                      <PolarGrid stroke="#334155" />
                      <PolarAngleAxis dataKey="layer" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <PolarRadiusAxis domain={[0, 1]} tick={{ fontSize: 9 }} />
                      <Radar dataKey="score" stroke="#0ea5e9" fill="#0ea5e9" fillOpacity={0.35} />
                      <Tooltip />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className={`rounded-xl border p-4 ${cardCls}`}>
                <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
                  Layer Scores (Weakest Highlighted)
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={layerChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                      <XAxis dataKey="layer" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="score" radius={[4, 4, 0, 0]}>
                        {layerChartData.map((entry) => (
                          <Cell
                            key={entry.layer}
                            fill={entry.layer === data.weakest_layer ? "#f59e0b" : "#0ea5e9"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Eigenvalue Map + Nyquist */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className={`rounded-xl border p-4 ${cardCls}`}>
                <h3 className="text-xs font-semibold uppercase text-slate-400 mb-1">
                  Complex-Plane Eigenvalues (Hover for Mode & Participation)
                </h3>
                <PlotlyChart
                  testId="eigenvalue-plot"
                  data={eigPlotData}
                  layout={{
                    xaxis: { title: "Real σ (1/s)", zeroline: true, zerolinecolor: "#ef4444" },
                    yaxis: { title: "Imag ω (rad/s)", zeroline: true },
                    font: { color: dark ? "#cbd5e1" : "#334155", size: 11 },
                    showlegend: false,
                  }}
                />
              </div>

              <div className={`rounded-xl border p-4 ${cardCls}`}>
                <h3 className="text-xs font-semibold uppercase text-slate-400 mb-1">
                  Nyquist Plot of L_p(jω) (η_imp = {data.impedance.eta_imp.toFixed(3)})
                </h3>
                <PlotlyChart
                  testId="nyquist-plot"
                  data={nyquistPlotData}
                  layout={{
                    xaxis: { title: "Real{L_p}", zeroline: true },
                    yaxis: { title: "Imag{L_p}", zeroline: true },
                    font: { color: dark ? "#cbd5e1" : "#334155", size: 11 },
                    showlegend: false,
                  }}
                />
              </div>
            </div>

            {/* Bode & Time-Domain Responses */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className={`rounded-xl border p-4 ${cardCls}`}>
                <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
                  Minor-Loop Gain Bode Magnitude (dB)
                </h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={bodeData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                      <XAxis dataKey="freq" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="mag_db" stroke="#8b5cf6" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className={`rounded-xl border p-4 ${cardCls}`}>
                <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
                  Nonlinear Time-Domain POI Voltage |V_p|(t)
                </h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={tdData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                      <XAxis dataKey="t" tick={{ fontSize: 10 }} />
                      <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="v_pu" stroke="#10b981" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
