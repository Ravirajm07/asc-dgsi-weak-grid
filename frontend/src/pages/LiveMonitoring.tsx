import { useEffect, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

interface Props {
  dark: boolean;
}

interface TelemetryPoint {
  t_s: number;
  asc_dgsi: number;
  class_name: string;
  v_pu: number | null;
  freq_hz: number | null;
  layers: Record<string, number>;
  weakest_layer: string;
}

interface AlarmEntry {
  t_s: number;
  severity: string;
  message: string;
  recommended_action: string;
}

export function LiveMonitoring({ dark }: Props) {
  const [series, setSeries] = useState<TelemetryPoint[]>([]);
  const [alarms, setAlarms] = useState<AlarmEntry[]>([]);
  const [latest, setLatest] = useState<TelemetryPoint | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/monitor`);
    wsRef.current = ws;
    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      const pt: TelemetryPoint = {
        t_s: msg.t_s,
        asc_dgsi: msg.asc_dgsi,
        class_name: msg.class_name,
        v_pu: msg.pmu?.v_pu ?? null,
        freq_hz: msg.pmu?.freq_hz ?? null,
        layers: msg.layers,
        weakest_layer: msg.weakest_layer,
      };
      setLatest(pt);
      setSeries((prev) => [...prev.slice(-60), pt]);
      if (msg.alarm) {
        setAlarms((prev) => [msg.alarm, ...prev.slice(0, 19)]);
      }
    };
    return () => ws.close();
  }, []);

  const sendEvent = (event: string) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ event }));
    }
  };

  const cardCls = dark ? "bg-slate-900/90 border-slate-800" : "bg-white border-slate-200 shadow-sm";

  return (
    <div className="space-y-4">
      <div className={`rounded-xl border p-4 flex flex-wrap items-center justify-between gap-3 ${cardCls}`}>
        <div className="flex items-center gap-3">
          <span
            className={`w-2.5 h-2.5 rounded-full ${connected ? "bg-emerald-500 animate-pulse" : "bg-red-500"}`}
          />
          <span className="text-sm font-semibold">Live PMU Telemetry Stream (WS /ws/monitor)</span>
          {latest && (
            <span className="text-xs px-2.5 py-0.5 rounded-full bg-slate-800 text-sky-400 font-mono">
              t={latest.t_s.toFixed(1)}s | ASC-DGSI={latest.asc_dgsi.toFixed(3)} ({latest.class_name})
            </span>
          )}
        </div>

        <div className="flex flex-wrap gap-2 text-xs">
          <button onClick={() => sendEvent("lose_sg")} className="px-2.5 py-1.5 rounded bg-amber-600 text-white">
            Lose SG (+15% IRES)
          </button>
          <button onClick={() => sendEvent("add_delay")} className="px-2.5 py-1.5 rounded bg-orange-600 text-white">
            Add Delay (+40 ms)
          </button>
          <button onClick={() => sendEvent("trip_syncon")} className="px-2.5 py-1.5 rounded bg-red-600 text-white">
            Trip SynCon
          </button>
          <button onClick={() => sendEvent("enable_gfm")} className="px-2.5 py-1.5 rounded bg-emerald-600 text-white">
            Activate GFM + SynCon
          </button>
          <button onClick={() => sendEvent("reset")} className="px-2.5 py-1.5 rounded bg-slate-700 text-white">
            Reset
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className={`rounded-xl border p-4 ${cardCls}`}>
          <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
            Real-Time ASC–DGSI Trajectory
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                <XAxis dataKey="t_s" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="asc_dgsi" stroke="#0ea5e9" dot={false} strokeWidth={2.2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className={`rounded-xl border p-4 ${cardCls}`}>
          <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
            PMU POI Voltage Magnitude (pu)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                <XAxis dataKey="t_s" tick={{ fontSize: 10 }} />
                <YAxis domain={[0.92, 1.15]} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="v_pu" stroke="#10b981" dot={false} strokeWidth={2} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className={`rounded-xl border p-4 ${cardCls}`}>
        <h3 className="text-xs font-semibold uppercase text-slate-400 mb-2">
          Operational Alarm Log (Class Drop Alerts — Section 3.7 Step 6)
        </h3>
        {alarms.length === 0 ? (
          <div className="text-xs text-slate-400">No class-drop alarms yet. Inject a stress event above to test transition alerts.</div>
        ) : (
          <div className="space-y-1.5 max-h-48 overflow-y-auto text-xs">
            {alarms.map((a, idx) => (
              <div key={idx} className="p-2 rounded bg-red-500/10 border border-red-500/30 flex justify-between gap-4">
                <div>
                  <span className="font-bold text-red-400">[{a.severity} t={a.t_s}s]</span> {a.message}
                </div>
                <div className="text-amber-300 shrink-0">{a.recommended_action}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
