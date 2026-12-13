import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { HistoricalPoint } from "../types/api";

interface PriceOverlayChartProps {
  ticker: string;
  series: HistoricalPoint[];
  activeThreshold: number;
}

interface NormalizedRow {
  date: string;
  stockNorm: number | null;
  btcNorm: number | null;
  dxyNorm: number | null;
  stockClose: number;
  btcClose: number | null;
  dxyClose: number | null;
  prob: number | null;
  isBuySignal: boolean;
}

export function PriceOverlayChart({
  ticker,
  series,
  activeThreshold,
}: PriceOverlayChartProps) {
  const [showStock, setShowStock] = useState(true);
  const [showBtc, setShowBtc] = useState(true);
  const [showDxy, setShowDxy] = useState(true);
  const [showSignals, setShowSignals] = useState(true);

  const chartData = useMemo<NormalizedRow[]>(() => {
    if (!series.length) return [];
    const baseStock = series[0].stock_close;
    const baseBtc = series.find((p) => p.btc_close !== null)?.btc_close ?? null;
    const baseDxy = series.find((p) => p.dxy_close !== null)?.dxy_close ?? null;

    return series.map((pt) => ({
      date: pt.date,
      stockNorm: baseStock ? Number(((pt.stock_close / baseStock) * 100).toFixed(2)) : null,
      btcNorm:
        baseBtc && pt.btc_close !== null
          ? Number(((pt.btc_close / baseBtc) * 100).toFixed(2))
          : null,
      dxyNorm:
        baseDxy && pt.dxy_close !== null
          ? Number(((pt.dxy_close / baseDxy) * 100).toFixed(2))
          : null,
      stockClose: pt.stock_close,
      btcClose: pt.btc_close,
      dxyClose: pt.dxy_close,
      prob: pt.prob,
      isBuySignal: pt.prob !== null && pt.prob >= activeThreshold,
    }));
  }, [series, activeThreshold]);

  if (!series.length) {
    return (
      <section className="rounded-xl border border-terminal-border bg-terminal-panel p-6 text-sm text-terminal-muted">
        No historical cross-market data available for {ticker}.
      </section>
    );
  }

  return (
    <section
      aria-label="Normalized cross-market price overlay chart"
      className="rounded-xl border border-terminal-border bg-terminal-panel p-5"
    >
      <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Cross-Market Price Overlay (Base = 100)
          </h3>
          <p className="text-xs text-terminal-muted">
            {ticker} &amp; BTC-USD (Left Axis) vs. DXY (Right Axis) with OOF/Holdout Buy Markers
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => setShowStock((v) => !v)}
            className={`rounded-md border px-2.5 py-1 font-medium transition ${
              showStock
                ? "border-blue-500/60 bg-blue-500/20 text-blue-300"
                : "border-terminal-border bg-terminal-bg text-slate-500"
            }`}
          >
            {ticker}
          </button>
          <button
            type="button"
            onClick={() => setShowBtc((v) => !v)}
            className={`rounded-md border px-2.5 py-1 font-medium transition ${
              showBtc
                ? "border-amber-500/60 bg-amber-500/20 text-amber-300"
                : "border-terminal-border bg-terminal-bg text-slate-500"
            }`}
          >
            BTC-USD
          </button>
          <button
            type="button"
            onClick={() => setShowDxy((v) => !v)}
            className={`rounded-md border px-2.5 py-1 font-medium transition ${
              showDxy
                ? "border-violet-500/60 bg-violet-500/20 text-violet-300"
                : "border-terminal-border bg-terminal-bg text-slate-500"
            }`}
          >
            DXY
          </button>
          <button
            type="button"
            onClick={() => setShowSignals((v) => !v)}
            className={`rounded-md border px-2.5 py-1 font-medium transition ${
              showSignals
                ? "border-emerald-500/60 bg-emerald-500/20 text-emerald-300"
                : "border-terminal-border bg-terminal-bg text-slate-500"
            }`}
          >
            Buy Markers
          </button>
        </div>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
            <CartesianGrid stroke="#1c2536" strokeDasharray="3 3" />
            <XAxis
              dataKey="date"
              tick={{ fill: "#8b98b0", fontSize: 11 }}
              minTickGap={24}
              stroke="#1c2536"
            />
            <YAxis
              yAxisId="left"
              domain={["auto", "auto"]}
              tick={{ fill: "#8b98b0", fontSize: 11 }}
              stroke="#1c2536"
              width={48}
            />
            <YAxis
              yAxisId="right"
              orientation="right"
              domain={["auto", "auto"]}
              tick={{ fill: "#a78bfa", fontSize: 11 }}
              stroke="#1c2536"
              width={48}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0e1420",
                borderColor: "#1c2536",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              formatter={(value: unknown, name: string | number, item: { payload?: NormalizedRow }) => {
                const row = item?.payload;
                const nameStr = String(name);
                if (!row) return [String(value), nameStr];
                if (nameStr === ticker) {
                  return [`${value} ($${row.stockClose.toFixed(2)})`, ticker];
                }
                if (nameStr === "BTC-USD" && row.btcClose !== null) {
                  return [`${value} ($${row.btcClose.toLocaleString()})`, "BTC-USD"];
                }
                if (nameStr === "DXY" && row.dxyClose !== null) {
                  return [`${value} (${row.dxyClose.toFixed(2)})`, "DXY"];
                }
                return [String(value), nameStr];
              }}
              labelFormatter={(label: string | number) => `Date: ${label}`}
            />
            {showStock && (
              <Line
                yAxisId="left"
                type="monotone"
                dataKey="stockNorm"
                name={ticker}
                stroke="#3b82f6"
                strokeWidth={2}
                dot={(props: { cx?: number; cy?: number; payload?: NormalizedRow; index?: number }) => {
                  const { cx, cy, payload, index } = props;
                  if (
                    !showSignals ||
                    cx === undefined ||
                    cy === undefined ||
                    !payload?.isBuySignal
                  ) {
                    return <g key={`empty-${index ?? 0}`} />;
                  }
                  return (
                    <circle
                      key={`sig-${payload.date}`}
                      cx={cx}
                      cy={cy}
                      r={4.5}
                      fill="#10b981"
                      stroke="#070b12"
                      strokeWidth={1.5}
                    />
                  );
                }}
                activeDot={{ r: 5 }}
              />
            )}
            {showBtc && (
              <Line
                yAxisId="left"
                type="monotone"
                dataKey="btcNorm"
                name="BTC-USD"
                stroke="#f59e0b"
                strokeWidth={1.75}
                dot={false}
              />
            )}
            {showDxy && (
              <Line
                yAxisId="right"
                type="monotone"
                dataKey="dxyNorm"
                name="DXY"
                stroke="#a78bfa"
                strokeWidth={1.75}
                strokeDasharray="4 2"
                dot={false}
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
