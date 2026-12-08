import { useState } from "react";
import { Activity, BarChart3, Cpu, MapPin, Moon, Sun, Wrench } from "lucide-react";
import { LiveAssessment } from "./pages/LiveAssessment";
import { NetworkScreening } from "./pages/NetworkScreening";
import { LiveMonitoring } from "./pages/LiveMonitoring";
import { Planning } from "./pages/Planning";
import { ResultsReproduction } from "./pages/ResultsReproduction";

type TabId = "assess" | "network" | "monitor" | "plan" | "results";

export function App() {
  const [tab, setTab] = useState<TabId>("assess");
  const [dark, setDark] = useState(true);
  const [selectedPoi, setSelectedPoi] = useState("POI_40");

  const tabs: Array<{ id: TabId; label: string; icon: any }> = [
    { id: "assess", label: "Live Assessment", icon: Cpu },
    { id: "network", label: "Network & Screening", icon: MapPin },
    { id: "monitor", label: "Live Monitoring", icon: Activity },
    { id: "plan", label: "Planning", icon: Wrench },
    { id: "results", label: "Results & Reproduction", icon: BarChart3 },
  ];

  return (
    <div className={dark ? "min-h-screen bg-slate-950 text-slate-100" : "min-h-screen bg-slate-50 text-slate-900"}>
      <header
        className={`border-b sticky top-0 z-20 backdrop-blur ${
          dark ? "bg-slate-950/90 border-slate-800" : "bg-white/90 border-slate-200"
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-bold tracking-tight">
              ASC–DGSI Multidomain Grid-Strength Platform
            </h1>
            <p className="text-[11px] text-slate-400">
              Modified IEEE 39-Bus Benchmark | AFL · VSI · DSI · HSI · ISI · SCI · CSI · RPI
            </p>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5">
            {tabs.map((t) => {
              const Icon = t.icon;
              const active = tab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                    active
                      ? "bg-sky-600 text-white"
                      : dark
                      ? "text-slate-300 hover:bg-slate-800"
                      : "text-slate-600 hover:bg-slate-100"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {t.label}
                </button>
              );
            })}

            <button
              onClick={() => setDark(!dark)}
              aria-label="Toggle theme"
              className={`ml-2 p-2 rounded-lg border ${
                dark ? "border-slate-700 bg-slate-900 text-amber-300" : "border-slate-300 bg-white text-slate-700"
              }`}
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </nav>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-5">
        {tab === "assess" && <LiveAssessment dark={dark} initialPoi={selectedPoi} />}
        {tab === "network" && (
          <NetworkScreening
            dark={dark}
            onSelectPoi={(poi) => {
              setSelectedPoi(poi);
              setTab("assess");
            }}
          />
        )}
        {tab === "monitor" && <LiveMonitoring dark={dark} />}
        {tab === "plan" && <Planning dark={dark} />}
        {tab === "results" && <ResultsReproduction dark={dark} />}
      </main>
    </div>
  );
}

export default App;
