import { AlertTriangle, RefreshCw } from "lucide-react";

interface ErrorBannerProps {
  title?: string;
  message: string;
  errorCode?: string;
  requestId?: string | null;
  onRetry?: () => void;
}

export function ErrorBanner({
  title = "Request Error",
  message,
  errorCode,
  requestId,
  onRetry,
}: ErrorBannerProps) {
  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-3 text-rose-200 sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" aria-hidden="true" />
        <div className="space-y-0.5 text-sm">
          <div className="flex flex-wrap items-center gap-2 font-semibold text-rose-100">
            <span>{title}</span>
            {errorCode && (
              <span className="rounded bg-rose-900/70 px-1.5 py-0.5 font-mono text-xs text-rose-300">
                {errorCode}
              </span>
            )}
          </div>
          <p className="text-rose-200/90">{message}</p>
          {requestId && (
            <p className="font-mono text-xs text-rose-300/70">Request ID: {requestId}</p>
          )}
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-rose-500/40 bg-rose-900/40 px-3 py-1.5 text-xs font-medium text-rose-100 transition hover:bg-rose-900/70"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          Retry
        </button>
      )}
    </div>
  );
}
