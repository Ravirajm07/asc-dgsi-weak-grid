import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { postPlan } from "../api";

interface Props {
  dark: boolean;
}

export function Planning({ dark }: Props) {
  const [penetration, setPenetration] = useState(90);
  const [lambdaC, setLambdaC] = useState(0.2);
  const [plan, setPlan] = useState<{
    baseline: Record<string, any>;
    recommended: Record<string, any>;
    candidates: Array<Record<string, any>>;
  } | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const h = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await postPlan(
          {
            ires_penetration_pct: penetration,
            load_scale: 1.0,
            line_impedance_scale: 1.0,
            ibr_output_scale: 1.0,
            control_mode: "GFL",
            pll_bw_hz: 20,
            current_loop_bw_hz: 180,
            delay_ms: 45,
            gfm_virtual_inertia_s: 4.0,
            gfm_virtual_damping_pu: 0.85,
            gfm_virtual_x_pu: 0.14,
            hybrid_gfm_share: 0.5,
            syncon_mvar: 0,
            syncon_xdpp_pu: 0.16,
            syncon_h_s: 1.8,
            syncon_d_pu: 2.2,
            syncon_avr_pss: true,
            study_poi_name: "POI_40",
            disturbance_type: "ibr_step",
            weight_scheme: "fitted",
            include_time_domain: false,
          },
          lambdaC
        );
        setPlan(res);
      } finally {
        setLoading(false);
      }
    }, 200);
    return () => clearTimeout(h);
  }, [penetration, lambdaC]);

  const cardCls = dark ? "bg-slate-900/90 border-slate-800" : "bg-white border-slate-200 shadow-sm";

  return (
    <div className="space-y-4">
      <div className={`rounded-xl border p-4 flex flex-wrap items-center gap-6 ${cardCls}`}>
        <div className="w-60 text-xs">
          <div className="flex justify-between mb-1">
            <span>Target IRES Penetration</span>
            <span className="font-mono font-bold">{penetration}%</span>
          </div>
          <input type="range" min={50} max={90} value={penetration} onChange={(e) => setPenetration(Number(e.target.value))} className="w-full accent-sky-500" />
        </div>
        <div className="w-60 text-xs">
          <div className="flex justify-between mb-1">
            <span>Cost Weight λ_C (Eq. 49)</span>
            <span className="font-mono font-bold">{lambdaC.toFixed(2)}</span>
          </div>
          <input type="range" min={0} max={0.8} step={0.05} value={lambdaC} onChange={(e) => setLambdaC(Number(e.target.value))} className="w-full accent-emerald-500" />
        </div>
        {loading && <span className="text-xs text-amber-400">Optimizing Eq. (49)...</span>}
      </div>

      {plan && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className={`rounded-xl border p-4 ${cardCls}`}>
              <div className="text-xs uppercase text-slate-400">Uncompensated Baseline</div>
              <div className="text-2xl font-bold mt-1">
                {Number(plan.baseline.asc_dgsi).toFixed(3)}{" "}
                <span className="text-sm font-medium text-red-400">({plan.baseline.class_name})</span>
              </div>
              <div className="text-xs text-slate-400 mt-1">
                SCR={Number(plan.baseline.scr_eff).toFixed(2)}, ζ_min={Number(plan.baseline.zeta_min).toFixed(4)}, η_imp={Number(plan.baseline.eta_imp).toFixed(3)}
              </div>
            </div>
            <div className={`rounded-xl border p-4 border-emerald-500/40 ${cardCls}`}>
              <div className="text-xs uppercase text-emerald-400">Eq. (49) Optimal Reinforcement Plan</div>
              <div className="text-2xl font-bold mt-1">
                {Number(plan.recommended.asc_dgsi).toFixed(3)}{" "}
                <span className="text-sm font-medium text-emerald-400">({plan.recommended.class_name})</span>
              </div>
              <div className="text-xs mt-1">
                SynCon: <b>{plan.recommended.syncon_mvar} Mvar</b> | Mode: <b>{plan.recommended.control_mode}</b> | PLL: <b>{plan.recommended.pll_bw_hz} Hz</b> | Curtailment: <b>{plan.recommended.curtailment_pct}%</b>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className={`rounded-xl border p-4 ${cardCls}`}>
              <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
                Effective SCR vs ASC–DGSI Across Support Options (Fig. 9 Interactive)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={plan.candidates}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                    <XAxis dataKey="scr_eff" tickFormatter={(v) => Number(v).toFixed(2)} tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="asc_dgsi" stroke="#10b981" strokeWidth={2.2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className={`rounded-xl border p-4 overflow-x-auto ${cardCls}`}>
              <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">Candidate Trade-off Frontier</h3>
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-700/50 text-slate-400 text-left">
                    <th className="py-1.5">SynCon</th>
                    <th>Mode</th>
                    <th>PLL</th>
                    <th>SCR_eff</th>
                    <th>ASC-DGSI</th>
                    <th>Obj</th>
                    <th>Class</th>
                  </tr>
                </thead>
                <tbody>
                  {plan.candidates.map((c, i) => (
                    <tr key={i} className="border-b border-slate-800/40">
                      <td className="py-1.5 font-mono">{c.syncon_mvar} Mvar</td>
                      <td>{c.control_mode}</td>
                      <td className="font-mono">{c.pll_bw_hz} Hz</td>
                      <td className="font-mono">{Number(c.scr_eff).toFixed(2)}</td>
                      <td className="font-mono font-semibold">{Number(c.asc_dgsi).toFixed(3)}</td>
                      <td className="font-mono">{Number(c.objective).toFixed(3)}</td>
                      <td>{c.class_name}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
