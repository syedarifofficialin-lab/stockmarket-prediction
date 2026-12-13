import type { ConfusionMatrixData } from "../types/api";

interface ConfusionMatrixProps {
  matrix?: ConfusionMatrixData;
  splitLabel: string;
}

export function ConfusionMatrix({ matrix, splitLabel }: ConfusionMatrixProps) {
  if (!matrix) {
    return (
      <section className="rounded-xl border border-terminal-border bg-terminal-panel p-5 text-sm text-terminal-muted">
        Confusion matrix unavailable.
      </section>
    );
  }

  const total = Math.max(1, matrix.tn + matrix.fp + matrix.fn + matrix.tp);
  const cells = [
    { label: "True Negative", sub: "Actual 0 / Pred 0", count: matrix.tn, tone: "emerald" },
    { label: "False Positive", sub: "Actual 0 / Pred 1", count: matrix.fp, tone: "rose" },
    { label: "False Negative", sub: "Actual 1 / Pred 0", count: matrix.fn, tone: "amber" },
    { label: "True Positive", sub: "Actual 1 / Pred 1", count: matrix.tp, tone: "emerald" },
  ] as const;

  const toneStyle = (tone: "emerald" | "rose" | "amber", ratio: number) => {
    const alpha = Math.min(0.45, Math.max(0.1, ratio * 0.65)).toFixed(2);
    if (tone === "emerald") {
      return { backgroundColor: `rgba(16, 185, 129, ${alpha})`, borderColor: "rgba(16, 185, 129, 0.35)" };
    }
    if (tone === "rose") {
      return { backgroundColor: `rgba(244, 63, 94, ${alpha})`, borderColor: "rgba(244, 63, 94, 0.35)" };
    }
    return { backgroundColor: `rgba(245, 158, 11, ${alpha})`, borderColor: "rgba(245, 158, 11, 0.35)" };
  };

  return (
    <section
      aria-label="Confusion matrix"
      className="rounded-xl border border-terminal-border bg-terminal-panel p-5"
    >
      <div className="mb-4">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
          Confusion Matrix ({splitLabel})
        </h3>
        <p className="text-xs text-terminal-muted">Counts and share of {total} evaluated days</p>
      </div>

      <div className="grid grid-cols-2 gap-3">
        {cells.map((cell) => {
          const pct = (cell.count / total) * 100;
          return (
            <div
              key={cell.label}
              style={toneStyle(cell.tone, cell.count / total)}
              className="rounded-lg border p-4 transition"
            >
              <div className="text-xs font-semibold text-slate-200">{cell.label}</div>
              <div className="text-[11px] text-slate-400">{cell.sub}</div>
              <div className="mt-3 flex items-baseline justify-between">
                <span className="font-mono text-2xl font-bold text-white">{cell.count}</span>
                <span className="font-mono text-xs font-semibold text-slate-200">
                  {pct.toFixed(1)}%
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
