import { useEffect, useState } from "react";
import { getAllResults, getFigureUrl } from "../api";

interface Props {
  dark: boolean;
}

export function ResultsReproduction({ dark }: Props) {
  const [res, setRes] = useState<any>(null);

  useEffect(() => {
    getAllResults().then(setRes).catch(console.error);
  }, []);

  const cardCls = dark ? "bg-slate-900/90 border-slate-800" : "bg-white border-slate-200 shadow-sm";

  if (!res) {
    return <div className="text-sm text-slate-400 p-6">Loading computed evaluation tables and figures...</div>;
  }

  return (
    <div className="space-y-6">
      {/* Table 7 & Table 8 */}
      <div className={`rounded-xl border p-4 overflow-x-auto ${cardCls}`}>
        <h3 className="text-sm font-semibold mb-3">Table 7 & Table 8: Reproduced (Computed) vs Paper (Reported)</h3>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-700/50 text-slate-400 text-left">
              <th className="py-2">Case</th>
              <th>AFL (Comp / Rep)</th>
              <th>SCR (Comp / Rep)</th>
              <th>|V_p| (Comp / Rep)</th>
              <th>ζ_min (Comp / Rep)</th>
              <th>η_imp (Comp / Rep)</th>
              <th>Fitted (Comp / Rep)</th>
              <th>Equal Mean</th>
              <th>Class (Comp / Rep)</th>
            </tr>
          </thead>
          <tbody>
            {res.table7.map((r7: any, idx: number) => {
              const r8 = res.table8[idx];
              return (
                <tr key={r7.case} className="border-b border-slate-800/40">
                  <td className="py-2 font-bold">{r7.case}</td>
                  <td className="font-mono">{r7.afl_gva.computed.toFixed(2)} / {r7.afl_gva.reported.toFixed(2)}</td>
                  <td className="font-mono">{r7.scr.computed.toFixed(2)} / {r7.scr.reported.toFixed(2)}</td>
                  <td className="font-mono">{r7.v_pu.computed.toFixed(3)} / {r7.v_pu.reported.toFixed(3)}</td>
                  <td className="font-mono">{r7.zeta_min.computed.toFixed(3)} / {r7.zeta_min.reported.toFixed(3)}</td>
                  <td className="font-mono">{r7.eta_imp.computed.toFixed(2)} / {r7.eta_imp.reported.toFixed(2)}</td>
                  <td className="font-mono font-semibold">{r8.computed_fitted.toFixed(3)} / {r8.reported_score.toFixed(2)}</td>
                  <td className="font-mono">{r8.computed_equal.toFixed(3)}</td>
                  <td>{r8.class_computed} / {r8.class_reported}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Table 10 */}
      <div className={`rounded-xl border p-4 overflow-x-auto ${cardCls}`}>
        <h3 className="text-sm font-semibold mb-3">Table 10: Method Accuracy, 95% CI, Runtime & Wilcoxon Tests</h3>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-700/50 text-slate-400 text-left">
              <th className="py-2">Method</th>
              <th>Comp Acc (%)</th>
              <th>Held-out (%)</th>
              <th>Paper Acc (%)</th>
              <th>Std (pp)</th>
              <th>Runtime (s)</th>
              <th>Rank (Comp / Rep)</th>
              <th>Wilcoxon p</th>
            </tr>
          </thead>
          <tbody>
            {res.table10.map((r: any) => (
              <tr key={r.method} className="border-b border-slate-800/40">
                <td className="py-2 font-semibold">{r.method}</td>
                <td className="font-mono">{r.accuracy_computed !== null ? r.accuracy_computed.toFixed(2) : "N/R"}</td>
                <td className="font-mono">{r.heldout_accuracy_computed !== null ? r.heldout_accuracy_computed.toFixed(2) : "N/R"}</td>
                <td className="font-mono">{r.accuracy_reported !== null ? r.accuracy_reported.toFixed(1) : "N/R"}</td>
                <td className="font-mono">{r.std_computed !== null ? r.std_computed.toFixed(2) : "N/R"}</td>
                <td className="font-mono">{r.runtime_computed.toFixed(3)}</td>
                <td className="font-mono">{r.rank_computed ?? "N/A"} / {r.rank_reported ?? "N/A"}</td>
                <td className="font-mono">{r.wilcoxon_p_vs_asc !== null ? r.wilcoxon_p_vs_asc.toExponential(2) : "-"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Figures */}
      <div className={`rounded-xl border p-4 ${cardCls}`}>
        <h3 className="text-sm font-semibold mb-3">Computed Figures (Figs. 3–12)</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {(res.figures || []).map((fname: string) => (
            <div key={fname} className="rounded-lg border border-slate-700/40 p-2 bg-white">
              <img src={getFigureUrl(fname)} alt={fname} className="w-full h-auto" />
            </div>
          ))}
        </div>
      </div>

      {/* Reproduction report markdown */}
      {res.report_md && (
        <div className={`rounded-xl border p-4 ${cardCls}`}>
          <h3 className="text-sm font-semibold mb-2">Reproduction Audit Report (reports/reproduction_report.md)</h3>
          <pre className="text-xs whitespace-pre-wrap font-mono overflow-x-auto max-h-96 overflow-y-auto">
            {res.report_md}
          </pre>
        </div>
      )}
    </div>
  );
}
