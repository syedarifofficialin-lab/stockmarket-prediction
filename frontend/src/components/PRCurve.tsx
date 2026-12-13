import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { PRPoint } from "../types/api";

interface PRCurveProps {
  points: PRPoint[];
  currentRecall?: number;
  currentPrecision?: number;
  prAuc?: number;
  splitLabel: string;
}

export function PRCurve({
  points,
  currentRecall,
  currentPrecision,
  prAuc,
  splitLabel,
}: PRCurveProps) {
  if (!points.length) {
    return (
      <section className="rounded-xl border border-terminal-border bg-terminal-panel p-5 text-sm text-terminal-muted">
        Precision-Recall curve unavailable.
      </section>
    );
  }

  const sortedPoints = [...points].sort((a, b) => a.recall - b.recall);

  return (
    <section
      aria-label="Precision-Recall curve"
      className="rounded-xl border border-terminal-border bg-terminal-panel p-5"
    >
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Precision-Recall Curve ({splitLabel})
          </h3>
          <p className="text-xs text-terminal-muted">
            Amber marker shows active threshold operating point
          </p>
        </div>
        {prAuc !== undefined && (
          <span className="rounded bg-blue-500/15 px-2.5 py-1 font-mono text-xs font-semibold text-blue-300">
            PR-AUC {prAuc.toFixed(3)}
          </span>
        )}
      </div>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={sortedPoints} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
            <CartesianGrid stroke="#1c2536" strokeDasharray="3 3" />
            <XAxis
              dataKey="recall"
              type="number"
              domain={[0, 1]}
              tick={{ fill: "#8b98b0", fontSize: 11 }}
              stroke="#1c2536"
            />
            <YAxis
              dataKey="precision"
              type="number"
              domain={[0, 1]}
              tick={{ fill: "#8b98b0", fontSize: 11 }}
              stroke="#1c2536"
              width={40}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0e1420",
                borderColor: "#1c2536",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              formatter={(val: unknown) => [`${(Number(val) * 100).toFixed(1)}%`, "Precision"]}
              labelFormatter={(rec: string | number) => `Recall: ${(Number(rec) * 100).toFixed(1)}%`}
            />
            <Area
              type="monotone"
              dataKey="precision"
              stroke="#3b82f6"
              strokeWidth={2}
              fill="#3b82f6"
              fillOpacity={0.18}
            />
            {currentRecall !== undefined && currentPrecision !== undefined && (
              <ReferenceDot
                x={currentRecall}
                y={currentPrecision}
                r={6}
                fill="#f59e0b"
                stroke="#070b12"
                strokeWidth={2}
              />
            )}
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
