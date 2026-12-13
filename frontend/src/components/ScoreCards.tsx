import { AlertCircle, CheckCircle2 } from "lucide-react";
import type { ClassificationMetrics, MetricsResponse } from "../types/api";

export type EvalSplit = "oof" | "holdout";

interface ScoreCardsProps {
  metrics?: MetricsResponse;
  split: EvalSplit;
  onSplitChange: (split: EvalSplit) => void;
}

interface MetricCardDef {
  label: string;
  value: number;
  baseline?: number;
  format: "pct" | "dec";
}

function fmtVal(val: number, format: "pct" | "dec"): string {
  return format === "pct" ? `${(val * 100).toFixed(1)}%` : val.toFixed(3);
}

function fmtDelta(delta: number, format: "pct" | "dec"): string {
  const sign = delta >= 0 ? "+" : "";
  return format === "pct" ? `${sign}${(delta * 100).toFixed(1)}pp` : `${sign}${delta.toFixed(3)}`;
}

export function ScoreCards({ metrics, split, onSplitChange }: ScoreCardsProps) {
  if (!metrics) {
    return (
      <section className="rounded-xl border border-terminal-border bg-terminal-panel p-5 text-sm text-terminal-muted">
        Evaluation metrics will appear once the model finishes training.
      </section>
    );
  }

  const active: ClassificationMetrics = split === "oof" ? metrics.oof : metrics.holdout;
  const baselines = split === "oof" ? metrics.baselines_oof : metrics.baselines_holdout;
  const assessment =
    split === "oof" ? metrics.baseline_assessment_oof : metrics.baseline_assessment_holdout;
  const lrBase = baselines.logistic_only;
  const majBase = baselines.majority_class;

  const cards: MetricCardDef[] = [
    { label: "Precision", value: active.precision, baseline: lrBase?.precision, format: "pct" },
    { label: "Recall", value: active.recall, baseline: lrBase?.recall, format: "pct" },
    { label: "F1 Score", value: active.f1, baseline: lrBase?.f1, format: "pct" },
    { label: "Accuracy", value: active.accuracy, baseline: majBase?.accuracy, format: "pct" },
    { label: "ROC-AUC", value: active.roc_auc, baseline: lrBase?.roc_auc, format: "dec" },
    { label: "MCC", value: active.mcc, baseline: lrBase?.mcc, format: "dec" },
    { label: "Coverage", value: active.coverage, format: "pct" },
  ];

  const sigRet = active.mean_signaled_return;
  const allRet = active.mean_all_return;

  return (
    <section className="space-y-3" aria-label="Model performance scorecards">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Out-of-Sample Validation Metrics
          </h3>
          <span className="font-mono text-xs text-terminal-muted">
            (n={active.n_samples}, pos={(active.positive_rate * 100).toFixed(1)}%)
          </span>
        </div>

        <div className="flex items-center gap-3">
          {sigRet !== null && allRet !== null && (
            <div className="hidden rounded-md border border-terminal-border bg-terminal-panel px-3 py-1 font-mono text-xs text-terminal-muted md:block">
              Signaled Ret:{" "}
              <span className={sigRet >= allRet ? "text-emerald-400" : "text-rose-400"}>
                {(sigRet * 100).toFixed(3)}%
              </span>{" "}
              vs All: <span className="text-slate-300">{(allRet * 100).toFixed(3)}%</span>
            </div>
          )}

          <div
            role="group"
            aria-label="Validation split toggle"
            className="inline-flex rounded-lg border border-terminal-border bg-terminal-panel p-0.5"
          >
            <button
              type="button"
              onClick={() => onSplitChange("oof")}
              className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                split === "oof" ? "bg-blue-600 text-white" : "text-terminal-muted hover:text-slate-200"
              }`}
            >
              Walk-Forward OOF
            </button>
            <button
              type="button"
              onClick={() => onSplitChange("holdout")}
              className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                split === "holdout"
                  ? "bg-blue-600 text-white"
                  : "text-terminal-muted hover:text-slate-200"
              }`}
            >
              Untouched Holdout
            </button>
          </div>
        </div>
      </div>

      <div
        className={`flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs ${
          assessment.beats_all_baselines
            ? "border-emerald-500/30 bg-emerald-950/20 text-emerald-300"
            : "border-amber-500/40 bg-amber-950/25 text-amber-200"
        }`}
      >
        {assessment.beats_all_baselines ? (
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" aria-hidden="true" />
        ) : (
          <AlertCircle className="h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
        )}
        <span>{assessment.statement}</span>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
        {cards.map((card) => {
          const delta = card.baseline !== undefined ? card.value - card.baseline : null;
          const isPositive = delta !== null && delta >= 0;
          return (
            <div
              key={card.label}
              className="rounded-xl border border-terminal-border bg-terminal-panel p-4"
            >
              <div className="text-[11px] font-medium uppercase tracking-wider text-terminal-muted">
                {card.label}
              </div>
              <div className="mt-1.5 font-mono text-2xl font-bold text-slate-100">
                {fmtVal(card.value, card.format)}
              </div>
              {delta !== null ? (
                <div
                  className={`mt-1 font-mono text-[11px] font-medium ${
                    isPositive ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {fmtDelta(delta, card.format)} vs base
                </div>
              ) : (
                <div className="mt-1 font-mono text-[11px] text-slate-500">
                  {active.n_signaled} days flagged
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
