declare namespace Plotly {
  type Data = Record<string, unknown>;
  type Layout = Record<string, unknown>;
}

declare module "plotly.js-dist-min" {
  const PlotlyLib: {
    react: (
      root: HTMLElement,
      data: Plotly.Data[],
      layout?: Partial<Plotly.Layout>,
      config?: Record<string, unknown>
    ) => Promise<unknown>;
    purge: (root: HTMLElement) => void;
  };
  export default PlotlyLib;
}
