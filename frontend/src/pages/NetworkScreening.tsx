import { useEffect, useState } from "react";
import { postScreen } from "../api";

interface Props {
  dark: boolean;
  onSelectPoi: (poiName: string) => void;
}

export function NetworkScreening({ dark, onSelectPoi }: Props) {
  const [penetration, setPenetration] = useState(75);
  const [syncon, setSyncon] = useState(0);
  const [data, setData] = useState<{
    pois: Array<{
      poi_name: string;
      bus_num: number;
      afl_gva: number;
      scr: number;
      wscr: number;
      z_th_pu: number;
      v_pu: number;
      gamma_p: number;
      is_weak: boolean;
    }>;
    buses: Array<{
      id: number;
      name: string;
      v_pu: number;
      is_poi: boolean;
      is_study_poi: boolean;
      is_sg_online: boolean;
    }>;
    branches: Array<{ from: number; to: number; kind: string }>;
  } | null>(null);

  useEffect(() => {
    const h = setTimeout(() => {
      postScreen({
        ires_penetration_pct: penetration,
        load_scale: 1.0,
        line_impedance_scale: 1.0,
        control_mode: "GFL",
        syncon_mvar: syncon,
      })
        .then(setData)
        .catch(console.error);
    }, 150);
    return () => clearTimeout(h);
  }, [penetration, syncon]);

  const cardCls = dark
    ? "bg-slate-900/90 border-slate-800"
    : "bg-white border-slate-200 shadow-sm";

  // Deterministic circular/force-like layout for the 40 buses of IEEE 39-bus + POI_40
  const busPos = (id: number) => {
    if (id === 39) return { x: 640, y: 80 }; // POI_40 extended off Bus 25
    const angle = (id / 39) * 2 * Math.PI - Math.PI / 2;
    const rx = id >= 29 ? 235 : 175;
    const ry = id >= 29 ? 165 : 120;
    return { x: 340 + rx * Math.cos(angle), y: 215 + ry * Math.sin(angle) };
  };

  return (
    <div className="space-y-4">
      <div className={`rounded-xl border p-4 flex flex-wrap gap-6 items-center ${cardCls}`}>
        <div className="w-64 text-xs">
          <div className="flex justify-between mb-1">
            <span>System IRES Penetration</span>
            <span className="font-mono font-bold">{penetration}%</span>
          </div>
          <input
            type="range"
            min={25}
            max={90}
            value={penetration}
            onChange={(e) => setPenetration(Number(e.target.value))}
            className="w-full accent-sky-500"
          />
        </div>
        <div className="w-64 text-xs">
          <div className="flex justify-between mb-1">
            <span>POI SynCon Support</span>
            <span className="font-mono font-bold">{syncon} Mvar</span>
          </div>
          <input
            type="range"
            min={0}
            max={350}
            step={50}
            value={syncon}
            onChange={(e) => setSyncon(Number(e.target.value))}
            className="w-full accent-violet-500"
          />
        </div>
        <div className="text-xs text-slate-400">
          Stage I Screening (Eqs. 53–54): detailed dynamic/impedance layers execute only on weak POIs (Γ_p &gt; lim or SCR &lt; lim).
        </div>
      </div>

      {data && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className={`lg:col-span-6 rounded-xl border p-4 ${cardCls}`}>
            <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
              Modified IEEE 39-Bus + POI_40 One-Line Screening Map
            </h3>
            <svg viewBox="0 0 720 420" className="w-full h-80">
              {data.branches.map((br, idx) => {
                const p1 = busPos(br.from);
                const p2 = busPos(br.to);
                return (
                  <line
                    key={idx}
                    x1={p1.x}
                    y1={p1.y}
                    x2={p2.x}
                    y2={p2.y}
                    stroke={br.kind === "trafo" ? "#6366f1" : "#475569"}
                    strokeWidth={br.from === 39 || br.to === 39 ? 2.5 : 1.1}
                    strokeOpacity={0.65}
                  />
                );
              })}
              {data.buses.map((b) => {
                const pos = busPos(b.id);
                const poi = data.pois.find((p) => p.bus_num === b.id + 1);
                const fill = poi
                  ? poi.is_weak
                    ? "#ef4444"
                    : "#10b981"
                  : b.is_sg_online
                  ? "#0ea5e9"
                  : "#64748b";
                const r = b.is_study_poi ? 10 : poi ? 8 : 4.5;
                return (
                  <g
                    key={b.id}
                    className={poi ? "cursor-pointer" : ""}
                    onClick={() => poi && onSelectPoi(poi.poi_name)}
                  >
                    <circle cx={pos.x} cy={pos.y} r={r} fill={fill} stroke="#0f172a" strokeWidth={1.2} />
                    {(poi || b.is_study_poi) && (
                      <text x={pos.x + 10} y={pos.y + 4} fontSize="10" fill={dark ? "#e2e8f0" : "#0f172a"}>
                        {poi ? poi.poi_name : b.name}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
          </div>

          <div className={`lg:col-span-6 rounded-xl border p-4 overflow-x-auto ${cardCls}`}>
            <h3 className="text-xs font-semibold uppercase text-slate-400 mb-3">
              Stage I Candidate POI Ranking (Click to Assess)
            </h3>
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-700/50 text-slate-400 text-left">
                  <th className="py-2">POI</th>
                  <th>AFL (GVA)</th>
                  <th>SCR</th>
                  <th>WSCR</th>
                  <th>|V_p|</th>
                  <th>Γ_p</th>
                  <th>Status</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {data.pois.map((p) => (
                  <tr key={p.poi_name} className="border-b border-slate-800/50">
                    <td className="py-2 font-semibold">{p.poi_name}</td>
                    <td className="font-mono">{p.afl_gva.toFixed(2)}</td>
                    <td className="font-mono">{p.scr.toFixed(2)}</td>
                    <td className="font-mono">{p.wscr.toFixed(2)}</td>
                    <td className="font-mono">{p.v_pu.toFixed(3)}</td>
                    <td className="font-mono font-bold">{p.gamma_p.toFixed(3)}</td>
                    <td>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                          p.is_weak ? "bg-red-500/20 text-red-400" : "bg-emerald-500/20 text-emerald-400"
                        }`}
                      >
                        {p.is_weak ? "WEAK (P_weak)" : "Screened OK"}
                      </span>
                    </td>
                    <td>
                      <button
                        onClick={() => onSelectPoi(p.poi_name)}
                        className="px-2 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white text-[11px]"
                      >
                        Assess
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
