import { useEffect, useState } from "react";

interface ThresholdSliderProps {
  value: number;
  onDebouncedChange: (value: number) => void;
  disabled?: boolean;
}

export function ThresholdSlider({ value, onDebouncedChange, disabled = false }: ThresholdSliderProps) {
  const [localVal, setLocalVal] = useState<number>(value);

  useEffect(() => {
    setLocalVal(value);
  }, [value]);

  useEffect(() => {
    if (Math.abs(localVal - value) < 1e-4) {
      return;
    }
    const timer = window.setTimeout(() => {
      onDebouncedChange(Number(localVal.toFixed(2)));
    }, 250);
    return () => window.clearTimeout(timer);
  }, [localVal, value, onDebouncedChange]);

  return (
    <div className="flex flex-col gap-1 min-w-[200px]">
      <div className="flex items-center justify-between text-xs">
        <label htmlFor="threshold-slider" className="font-medium text-terminal-muted">
          Signal Threshold
        </label>
        <span className="font-mono font-semibold text-blue-400">{(localVal * 100).toFixed(0)}%</span>
      </div>
      <input
        id="threshold-slider"
        type="range"
        min={0.5}
        max={0.85}
        step={0.01}
        disabled={disabled}
        value={localVal}
        onChange={(e) => setLocalVal(parseFloat(e.target.value))}
        aria-valuemin={0.5}
        aria-valuemax={0.85}
        aria-valuenow={localVal}
        className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
      />
      <div className="flex justify-between font-mono text-[10px] text-slate-500">
        <span>0.50</span>
        <span>0.68</span>
        <span>0.85</span>
      </div>
    </div>
  );
}
