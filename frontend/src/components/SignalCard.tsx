import { ArrowUpRight, Calendar, Cpu, MinusCircle } from "lucide-react";
import type { PredictResponse } from "../types/api";

interface SignalCardProps {
  prediction?: PredictResponse;
  activeThreshold: number;
  isTraining: boolean;
  ticker: string;
}

export function SignalCard({ prediction, activeThreshold, isTraining, ticker }: SignalCardProps) {
  if (isTraining && !prediction) {
    return (
      <section className="rounded-xl border border-blue-500/30 bg-terminal-panel p-6">
        <div className="flex items-center justify-between">
          <span className="font-mono text-xs uppercase tracking-wider text-blue-400">
            Model Training In Progress
          </span>
          <span className="rounded-full bg-blue-500/15 px-2.5 py-0.5 font-mono text-xs text-blue-300">
            {ticker}
          </span>
        </div>
        <p className="mt-3 text-lg font-semibold text-slate-100">
          Training stacked cross-market ensemble for {ticker}...
        </p>
        <p className="mt-1 text-sm text-terminal-muted">
          Running Optuna walk-forward tuning, 5-fold purged CV, and isotonic calibration.
        </p>
      </section>
    );
  }

  if (!prediction) {
    return (
      <section className="rounded-xl border border-terminal-border bg-terminal-panel p-6">
        <p className="text-sm text-terminal-muted">No directional prediction loaded for {ticker}.</p>
      </section>
    );
  }

  const isBullish = prediction.probability >= activeThreshold;
  const probPct = (prediction.probability * 100).toFixed(1);
  const thrPct = (activeThreshold * 100).toFixed(0);

  return (
    <section
      aria-label="Next-day directional signal"
      className={`rounded-xl border p-6 transition ${
        isBullish
          ? "border-emerald-500/40 bg-gradient-to-br from-emerald-950/35 via-terminal-panel to-terminal-panel"
          : "border-terminal-border bg-terminal-panel"
      }`}
    >
      <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs font-semibold text-slate-200">
              {prediction.ticker}
            </span>
            <span className="text-xs uppercase tracking-wider text-terminal-muted">
              Next-Day Volatility-Adjusted Signal
            </span>
          </div>

          <div className="flex items-center gap-3">
            {isBullish ? (
              <ArrowUpRight className="h-8 w-8 text-emerald-400" aria-hidden="true" />
            ) : (
              <MinusCircle className="h-8 w-8 text-slate-400" aria-hidden="true" />
            )}
            <h2
              className={`text-2xl font-bold tracking-tight sm:text-3xl ${
                isBullish ? "text-emerald-400" : "text-slate-200"
              }`}
            >
              {isBullish ? "HIGH-CONFIDENCE BULLISH" : "NO SIGNAL"}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-terminal-muted">
            <span className="inline-flex items-center gap-1.5">
              <Calendar className="h-3.5 w-3.5" aria-hidden="true" />
              As of <strong className="font-mono text-slate-300">{prediction.as_of}</strong> (target{" "}
              <strong className="font-mono text-slate-300">{prediction.target_date}</strong>)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
              Model <strong className="font-mono text-slate-300">v{prediction.model_version}</strong>
            </span>
          </div>
        </div>

        <div className="flex items-center gap-6 rounded-lg border border-terminal-border bg-terminal-bg/60 px-5 py-4">
          <div>
            <div className="text-[11px] uppercase tracking-wider text-terminal-muted">
              Calibrated Prob
            </div>
            <div
              className={`mt-1 font-mono text-3xl font-bold ${
                isBullish ? "text-emerald-400" : "text-slate-100"
              }`}
            >
              {probPct}%
            </div>
          </div>
          <div className="h-10 w-px bg-terminal-border" />
          <div>
            <div className="text-[11px] uppercase tracking-wider text-terminal-muted">Threshold</div>
            <div className="mt-1 font-mono text-2xl font-semibold text-blue-400">{thrPct}%</div>
          </div>
        </div>
      </div>

      <div className="mt-4">
        <div className="relative h-2 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            className={`h-full transition-all duration-300 ${
              isBullish ? "bg-emerald-500" : "bg-blue-500"
            }`}
            style={{ width: `${Math.min(100, Math.max(0, prediction.probability * 100))}%` }}
          />
          <div
            className="absolute top-0 h-full w-0.5 bg-amber-400"
            style={{ left: `${Math.min(100, Math.max(0, activeThreshold * 100))}%` }}
            title={`Threshold: ${thrPct}%`}
          />
        </div>
      </div>
    </section>
  );
}
