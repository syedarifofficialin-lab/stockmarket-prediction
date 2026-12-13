import { Activity, Loader2, RefreshCw, Search } from "lucide-react";
import { FormEvent, useState } from "react";
import type { JobStatus } from "../types/api";
import { ThresholdSlider } from "./ThresholdSlider";

const TICKER_REGEX = /^[A-Z0-9.\-^]{1,12}$/;
const PRESET_TICKERS = ["QQQ", "SPY", "AAPL", "NVDA"];

interface HeaderProps {
  ticker: string;
  onSelectTicker: (ticker: string) => void;
  threshold: number;
  onThresholdChange: (threshold: number) => void;
  onRetrain: () => void;
  isTraining: boolean;
  jobStatus?: JobStatus | null;
}

export function Header({
  ticker,
  onSelectTicker,
  threshold,
  onThresholdChange,
  onRetrain,
  isTraining,
  jobStatus,
}: HeaderProps) {
  const [inputVal, setInputVal] = useState<string>(ticker);
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = inputVal.trim().toUpperCase();
    if (!TICKER_REGEX.test(cleaned)) {
      setValidationError("Use 1–12 valid ticker chars (A-Z, 0-9, ., -, ^).");
      return;
    }
    setValidationError(null);
    setInputVal(cleaned);
    onSelectTicker(cleaned);
  };

  const handlePreset = (sym: string) => {
    setValidationError(null);
    setInputVal(sym);
    onSelectTicker(sym);
  };

  return (
    <header className="sticky top-0 z-20 border-b border-terminal-border bg-terminal-bg/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-blue-500/30 bg-blue-500/10 text-blue-400">
            <Activity className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-slate-100 sm:text-lg">
              Cross-Market Trend Predictor
            </h1>
            <p className="text-xs text-terminal-muted">
              Causal BTC/ETH, USD, Rates &amp; Volatility Stacked Ensemble
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <form onSubmit={handleSubmit} className="flex flex-col gap-1">
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search
                  className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500"
                  aria-hidden="true"
                />
                <input
                  type="text"
                  aria-label="Ticker symbol"
                  value={inputVal}
                  onChange={(e) => {
                    setInputVal(e.target.value.toUpperCase());
                    if (validationError) setValidationError(null);
                  }}
                  placeholder="QQQ"
                  maxLength={12}
                  className="w-28 rounded-md border border-terminal-border bg-terminal-panel py-1.5 pl-8 pr-2.5 font-mono text-sm font-semibold uppercase text-slate-100 placeholder-slate-600 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                />
              </div>
              <button
                type="submit"
                className="rounded-md bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-blue-500"
              >
                Load
              </button>
              <div className="hidden items-center gap-1 sm:flex">
                {PRESET_TICKERS.map((sym) => (
                  <button
                    key={sym}
                    type="button"
                    onClick={() => handlePreset(sym)}
                    className={`rounded px-2 py-1 font-mono text-xs transition ${
                      ticker === sym
                        ? "border border-blue-500/50 bg-blue-500/20 text-blue-300"
                        : "border border-terminal-border bg-terminal-panel text-terminal-muted hover:text-slate-200"
                    }`}
                  >
                    {sym}
                  </button>
                ))}
              </div>
            </div>
            {validationError && (
              <span role="alert" className="text-[11px] text-rose-400">
                {validationError}
              </span>
            )}
          </form>

          <ThresholdSlider value={threshold} onDebouncedChange={onThresholdChange} disabled={isTraining} />

          <button
            type="button"
            onClick={onRetrain}
            disabled={isTraining}
            className="inline-flex items-center gap-2 rounded-md border border-terminal-border bg-terminal-panel px-3.5 py-2 text-xs font-semibold text-slate-100 transition hover:border-blue-500/50 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isTraining ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-400" aria-hidden="true" />
                <span>Training ({jobStatus ?? "running"})...</span>
              </>
            ) : (
              <>
                <RefreshCw className="h-3.5 w-3.5 text-blue-400" aria-hidden="true" />
                <span>Retrain Model</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
