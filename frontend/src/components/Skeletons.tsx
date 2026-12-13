export function CardSkeleton({ height = "h-36" }: { height?: string }) {
  return (
    <div
      aria-busy="true"
      aria-label="Loading panel"
      className={`${height} animate-pulse rounded-xl border border-terminal-border bg-terminal-panel p-5`}
    >
      <div className="h-3.5 w-32 rounded bg-slate-800" />
      <div className="mt-4 h-7 w-48 rounded bg-slate-800/90" />
      <div className="mt-3 h-3 w-64 rounded bg-slate-800/60" />
    </div>
  );
}

export function ChartSkeleton() {
  return (
    <div
      aria-busy="true"
      aria-label="Loading chart"
      className="h-80 animate-pulse rounded-xl border border-terminal-border bg-terminal-panel p-5"
    >
      <div className="flex items-center justify-between">
        <div className="h-4 w-44 rounded bg-slate-800" />
        <div className="flex gap-2">
          <div className="h-6 w-14 rounded bg-slate-800" />
          <div className="h-6 w-14 rounded bg-slate-800" />
        </div>
      </div>
      <div className="mt-6 h-56 w-full rounded bg-slate-800/50" />
    </div>
  );
}

export function ScoreCardsSkeleton() {
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
      {Array.from({ length: 7 }).map((_, idx) => (
        <div
          key={idx}
          aria-busy="true"
          className="h-24 animate-pulse rounded-xl border border-terminal-border bg-terminal-panel p-4"
        >
          <div className="h-3 w-16 rounded bg-slate-800" />
          <div className="mt-3 h-6 w-20 rounded bg-slate-800/90" />
          <div className="mt-2 h-2.5 w-14 rounded bg-slate-800/60" />
        </div>
      ))}
    </div>
  );
}
