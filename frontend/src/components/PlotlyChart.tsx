import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface Props {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  className?: string;
  testId?: string;
}

export function PlotlyChart({ data, layout, className = "w-full h-72", testId }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    Plotly.react(
      el,
      data,
      {
        margin: { l: 48, r: 16, t: 32, b: 40 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        ...layout,
      },
      { displayModeBar: false, responsive: true }
    );
    return () => {
      if (el) Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={ref} className={className} data-testid={testId} />;
}
