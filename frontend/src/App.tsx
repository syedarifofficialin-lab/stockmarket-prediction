import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ShieldAlert } from "lucide-react";
import { useEffect, useState } from "react";
import {
  ApiClientError,
  fetchHistorical,
  fetchMetrics,
  fetchPrediction,
  fetchTrainStatus,
  triggerTraining,
} from "./api/client";
import { ConfusionMatrix } from "./components/ConfusionMatrix";
import { ErrorBanner } from "./components/ErrorBanner";
import { FeatureImportanceChart } from "./components/FeatureImportanceChart";
import { Header } from "./components/Header";
import { PRCurve } from "./components/PRCurve";
import { PriceOverlayChart } from "./components/PriceOverlayChart";
import { type EvalSplit, ScoreCards } from "./components/ScoreCards";
import { SignalCard } from "./components/SignalCard";
import { CardSkeleton, ChartSkeleton, ScoreCardsSkeleton } from "./components/Skeletons";

export default function App() {
  const queryClient = useQueryClient();
  const [ticker, setTicker] = useState<string>("QQQ");
  const [customThreshold, setCustomThreshold] = useState<number | null>(null);
  const [evalSplit, setEvalSplit] = useState<EvalSplit>("oof");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);

  const predictQuery = useQuery({
    queryKey: ["predict", ticker],
    queryFn: () => fetchPrediction(ticker),
    retry: false,
  });

  useEffect(() => {
    if (predictQuery.data?.kind === "training") {
      setActiveJobId(predictQuery.data.job.job_id);
      setTrainError(null);
    }
  }, [predictQuery.data]);

  const statusQuery = useQuery({
    queryKey: ["train-status", activeJobId],
    queryFn: () => fetchTrainStatus(activeJobId!),
    enabled: activeJobId !== null,
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      if (st === "completed" || st === "failed") return false;
      return 2000;
    },
  });

  useEffect(() => {
    const st = statusQuery.data;
    if (!st) return;
    if (st.status === "completed") {
      setActiveJobId(null);
      setCustomThreshold(null);
      setTrainError(null);
      void queryClient.invalidateQueries({ queryKey: ["predict", ticker] });
      void queryClient.invalidateQueries({ queryKey: ["metrics", ticker] });
      void queryClient.invalidateQueries({ queryKey: ["historical", ticker] });
    } else if (st.status === "failed") {
      setActiveJobId(null);
      setTrainError(st.error ?? "Model training failed.");
    }
  }, [statusQuery.data, queryClient, ticker]);

  const metricsQuery = useQuery({
    queryKey: ["metrics", ticker, customThreshold],
    queryFn: () => fetchMetrics(ticker, customThreshold ?? undefined),
    retry: (failureCount, err) => {
      if (err instanceof ApiClientError && (err.statusCode === 404 || err.statusCode === 422)) {
        return false;
      }
      return failureCount < 1;
    },
  });

  const historicalQuery = useQuery({
    queryKey: ["historical", ticker, 90],
    queryFn: () => fetchHistorical(ticker, 90),
    retry: (failureCount, err) => {
      if (err instanceof ApiClientError && (err.statusCode === 404 || err.statusCode === 422)) {
        return false;
      }
      return failureCount < 1;
    },
  });

  const retrainMutation = useMutation({
    mutationFn: () => triggerTraining(ticker, false),
    onSuccess: (job) => {
      setTrainError(null);
      setActiveJobId(job.job_id);
    },
    onError: (err) => {
      if (err instanceof ApiClientError) {
        setTrainError(err.message);
      } else {
        setTrainError("Failed to trigger retraining.");
      }
    },
  });

  const handleSelectTicker = (nextTicker: string) => {
    setTicker(nextTicker);
    setCustomThreshold(null);
    setActiveJobId(null);
    setTrainError(null);
  };

  const prediction =
    predictQuery.data?.kind === "prediction" ? predictQuery.data.data : undefined;
  const activeThreshold =
    customThreshold ??
    metricsQuery.data?.active_threshold ??
    prediction?.threshold ??
    0.6;

  const isTraining =
    activeJobId !== null ||
    retrainMutation.isPending ||
    statusQuery.data?.status === "queued" ||
    statusQuery.data?.status === "running";

  const activeMetricsSplit =
    metricsQuery.data && (evalSplit === "oof" ? metricsQuery.data.oof : metricsQuery.data.holdout);

  const prCurvePoints =
    metricsQuery.data &&
    (evalSplit === "oof" ? metricsQuery.data.pr_curve_oof : metricsQuery.data.pr_curve_holdout);

  const primaryError =
    (predictQuery.error instanceof ApiClientError ? predictQuery.error : null) ??
    (historicalQuery.error instanceof ApiClientError ? historicalQuery.error : null);

  return (
    <div className="min-h-screen bg-terminal-bg text-slate-100">
      <Header
        ticker={ticker}
        onSelectTicker={handleSelectTicker}
        threshold={activeThreshold}
        onThresholdChange={setCustomThreshold}
        onRetrain={() => retrainMutation.mutate()}
        isTraining={isTraining}
        jobStatus={statusQuery.data?.status}
      />

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-950/20 px-3.5 py-2 text-xs text-amber-200">
          <ShieldAlert className="h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
          <span>Educational use, not financial advice.</span>
        </div>

        {trainError && (
          <ErrorBanner
            title="Training Error"
            message={trainError}
            onRetry={() => retrainMutation.mutate()}
          />
        )}

        {primaryError && (
          <ErrorBanner
            title={`API Error (${primaryError.statusCode})`}
            message={primaryError.message}
            errorCode={primaryError.errorCode}
            requestId={primaryError.requestId}
            onRetry={() => {
              void predictQuery.refetch();
              void metricsQuery.refetch();
              void historicalQuery.refetch();
            }}
          />
        )}

        {predictQuery.isLoading ? (
          <CardSkeleton height="h-40" />
        ) : (
          <SignalCard
            prediction={prediction}
            activeThreshold={activeThreshold}
            isTraining={isTraining}
            ticker={ticker}
          />
        )}

        {metricsQuery.isLoading ? (
          <ScoreCardsSkeleton />
        ) : (
          <ScoreCards
            metrics={metricsQuery.data}
            split={evalSplit}
            onSplitChange={setEvalSplit}
          />
        )}

        {historicalQuery.isLoading ? (
          <ChartSkeleton />
        ) : (
          <PriceOverlayChart
            ticker={ticker}
            series={historicalQuery.data?.series ?? []}
            activeThreshold={activeThreshold}
          />
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {predictQuery.isLoading ? (
            <ChartSkeleton />
          ) : (
            <FeatureImportanceChart
              drivers={prediction?.drivers ?? []}
              globalShap={metricsQuery.data?.shap_summary ?? []}
            />
          )}

          {metricsQuery.isLoading ? (
            <ChartSkeleton />
          ) : (
            <ConfusionMatrix
              matrix={activeMetricsSplit?.confusion_matrix}
              splitLabel={evalSplit === "oof" ? "Walk-Forward OOF" : "Untouched Holdout"}
            />
          )}
        </div>

        {metricsQuery.isLoading ? (
          <ChartSkeleton />
        ) : (
          <PRCurve
            points={prCurvePoints ?? []}
            currentRecall={activeMetricsSplit?.recall}
            currentPrecision={activeMetricsSplit?.precision}
            prAuc={activeMetricsSplit?.pr_auc}
            splitLabel={evalSplit === "oof" ? "Walk-Forward OOF" : "Untouched Holdout"}
          />
        )}
      </main>

      <footer className="border-t border-terminal-border py-4 text-center text-xs text-terminal-muted">
        Cross-Market Stock Trend Predictor &bull; Educational use, not financial advice.
      </footer>
    </div>
  );
}
