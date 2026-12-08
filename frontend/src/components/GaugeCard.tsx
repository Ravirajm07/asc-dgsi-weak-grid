interface Props {
  score: number;
  classNameStr: string;
  riskLevel: string;
  dark: boolean;
}

const CLASS_COLORS: Record<string, string> = {
  Secure: "#10b981",
  Acceptable: "#0ea5e9",
  Marginal: "#f59e0b",
  Critical: "#ef4444",
};

export function GaugeCard({ score, classNameStr, riskLevel, dark }: Props) {
  const clamped = Math.max(0, Math.min(1, score));
  const angleDeg = 180 - clamped * 180;
  const rad = (angleDeg * Math.PI) / 180;
  const cx = 130;
  const cy = 115;
  const r = 90;
  const nx = cx + (r - 12) * Math.cos(rad);
  const ny = cy - (r - 12) * Math.sin(rad);

  const arcPath = (startFrac: number, endFrac: number) => {
    const a1 = Math.PI * (1 - startFrac);
    const a2 = Math.PI * (1 - endFrac);
    const x1 = cx + r * Math.cos(a1);
    const y1 = cy - r * Math.sin(a1);
    const x2 = cx + r * Math.cos(a2);
    const y2 = cy - r * Math.sin(a2);
    return `M ${x1} ${y1} A ${r} ${r} 0 0 1 ${x2} ${y2}`;
  };

  const badgeColor = CLASS_COLORS[classNameStr] || "#64748b";

  return (
    <div
      className={`rounded-xl border p-4 flex flex-col items-center justify-center ${
        dark ? "bg-slate-900/90 border-slate-800" : "bg-white border-slate-200 shadow-sm"
      }`}
    >
      <div className="text-xs uppercase tracking-wider font-semibold text-slate-400 mb-1">
        Composite ASC–DGSI
      </div>
      <svg viewBox="0 0 260 135" className="w-60 h-32">
        <path d={arcPath(0, 0.35)} stroke="#ef4444" strokeWidth="14" fill="none" strokeLinecap="butt" />
        <path d={arcPath(0.35, 0.55)} stroke="#f59e0b" strokeWidth="14" fill="none" />
        <path d={arcPath(0.55, 0.75)} stroke="#0ea5e9" strokeWidth="14" fill="none" />
        <path d={arcPath(0.75, 1.0)} stroke="#10b981" strokeWidth="14" fill="none" />
        <line
          x1={cx}
          y1={cy}
          x2={nx}
          y2={ny}
          stroke={dark ? "#f8fafc" : "#0f172a"}
          strokeWidth="3.2"
          strokeLinecap="round"
        />
        <circle cx={cx} cy={cy} r="5.5" fill={badgeColor} />
        <text x="24" y="130" fontSize="10" fill="#94a3b8">
          0.00
        </text>
        <text x="120" y="18" fontSize="10" fill="#94a3b8">
          0.50
        </text>
        <text x="218" y="130" fontSize="10" fill="#94a3b8">
          1.00
        </text>
      </svg>
      <div className="flex items-baseline gap-3 -mt-2">
        <span data-testid="asc-dgsi-value" className="text-3xl font-bold tabular-nums">
          {clamped.toFixed(3)}
        </span>
        <span
          data-testid="asc-dgsi-class"
          className="px-2.5 py-0.5 rounded-full text-xs font-semibold text-white"
          style={{ backgroundColor: badgeColor }}
        >
          {classNameStr}
        </span>
      </div>
      <div className="text-xs text-slate-400 mt-1">Risk Level: {riskLevel}</div>
    </div>
  );
}
