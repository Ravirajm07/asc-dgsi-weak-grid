import type { AssessRequestPayload, AssessResponsePayload } from "./types";

const BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

export function getMonitorWsUrl(): string {
  if (BASE_URL) {
    const wsBase = BASE_URL.replace(/^http/i, "ws");
    return `${wsBase}/ws/monitor`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/monitor`;
}

export function getFigureUrl(filename: string): string {
  return `${BASE_URL}/api/figures/${filename}`;
}

export async function postAssess(payload: AssessRequestPayload): Promise<AssessResponsePayload> {
  const res = await fetch(`${BASE_URL}/api/assess`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Assess failed: ${res.status}`);
  return res.json();
}

export async function postScreen(payload: {
  ires_penetration_pct: number;
  load_scale: number;
  line_impedance_scale: number;
  control_mode: string;
  syncon_mvar: number;
}) {
  const res = await fetch(`${BASE_URL}/api/screen`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Screen failed: ${res.status}`);
  return res.json();
}

export async function postPlan(base: AssessRequestPayload, lambda_c: number) {
  const res = await fetch(`${BASE_URL}/api/plan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base, lambda_c }),
  });
  if (!res.ok) throw new Error(`Plan failed: ${res.status}`);
  return res.json();
}

export async function getAllResults() {
  const res = await fetch(`${BASE_URL}/api/results/all`);
  if (!res.ok) throw new Error(`Results failed: ${res.status}`);
  return res.json();
}

export async function getDefaults() {
  const res = await fetch(`${BASE_URL}/api/defaults`);
  if (!res.ok) throw new Error(`Defaults failed: ${res.status}`);
  return res.json();
}
