import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ShapDriver, ShapSummaryItem } from "../types/api";

interface FeatureImportanceChartProps {
  drivers?: ShapDriver[];
  globalShap?: ShapSummaryItem[];
}

export function FeatureImportanceChart({ drivers = [], globalShap = [] }: FeatureImportanceChartProps) {
  const [mode, setMode] = useState<"live" | "global">("live");

  const data =
    mode === "live"
      ? drivers.map((d) => ({
          feature: d.feature,
          value: d.shap_value,
          raw: d.feature_value,
        }))
      : globalShap.slice(0, 10).map((s) => ({
          feature: s.feature,
          value: s.mean_signed_shap,
          raw: s.mean_abs_shap,
        }));

  if (!data.length) {
    return (
      <section className="rounded-xl border border-terminal-border bg-terminal-panel p-5 text-sm text-terminal-muted">
        SHAP feature attribution will appear after prediction.
      </section>
    );
  }

  return (
    <section
      aria-label="SHAP feature importance chart"
      className="rounded-xl border border-terminal-border bg-terminal-panel p-5"
    >
      <div className="mb-4 flex items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            SHAP Feature Attribution
          </h3>
          <p className="text-xs text-terminal-muted">
            {mode === "live"
              ? "Top-8 signed drivers for next trading day"
              : "Top-10 global mean signed TreeExplainer SHAP"}
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-terminal-border bg-terminal-bg p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setMode("live")}
            className={`rounded-md px-2.5 py-1 font-medium transition ${
              mode === "live" ? "bg-blue-600 text-white" : "text-terminal-muted hover:text-slate-200"
            }`}
          >
            Live Top-8
          </button>
          <button
            type="button"
            onClick={() => setMode("global")}
            disabled={!globalShap.length}
            className={`rounded-md px-2.5 py-1 font-medium transition disabled:opacity-40 ${
              mode === "global"
                ? "bg-blue-600 text-white"
                : "text-terminal-muted hover:text-slate-200"
            }`}
          >
            Global
          </button>
        </div>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 4 }}>
            <CartesianGrid stroke="#1c2536" strokeDasharray="3 3" horizontal={false} />
            <XAxis type="number" tick={{ fill: "#8b98b0", fontSize: 11 }} stroke="#1c2536" />
            <YAxis
              type="category"
              dataKey="feature"
              width={145}
              tick={{ fill: "#cbd5e1", fontSize: 11 }}
              stroke="#1c2536"
            />
            <ReferenceLine x={0} stroke="#475569" />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0e1420",
                borderColor: "#1c2536",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              formatter={(val: unknown) => [Number(val).toFixed(4), "Signed SHAP"]}
            />
            <Bar dataKey="value" radius={[3, 3, 3, 3]}>
              {data.map((entry) => (
                <Cell key={entry.feature} fill={entry.value >= 0 ? "#10b981" : "#f43f5e"} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
