'use client';

import Link from 'next/link';
import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  ExternalLink,
  FlaskConical,
  Loader2,
  Play,
  RefreshCw,
} from 'lucide-react';
import type { EvaluationRunSummary } from '@/types/chat';

function formatPercent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export default function DiagnosticsPage() {
  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [mlflowUiUrl, setMlflowUiUrl] = useState<string>('http://localhost:5000');
  const [mlflowEnabled, setMlflowEnabled] = useState<boolean>(false);
  const [promptRef, setPromptRef] = useState<string | null>(null);
  const [modelLabel, setModelLabel] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [runningEval, setRunningEval] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      await fetch('/api/session', { method: 'POST' });
      const [healthRes, evalRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/evaluations'),
      ]);

      if (healthRes.ok) {
        const healthData = (await healthRes.json()) as {
          mlflow?: { enabled?: boolean; uiUrl?: string; prompt?: string } | null;
          llm?: { modelLabel?: string } | null;
        };
        if (healthData.mlflow?.uiUrl) {
          setMlflowUiUrl(healthData.mlflow.uiUrl);
        }
        setMlflowEnabled(Boolean(healthData.mlflow?.enabled));
        setPromptRef(healthData.mlflow?.prompt ?? null);
        setModelLabel(healthData.llm?.modelLabel ?? null);
      } else {
        setError('Unable to check backend health.');
      }

      if (evalRes.ok) {
        const evalData = (await evalRes.json()) as { runs?: EvaluationRunSummary[] };
        setRuns(evalData.runs || []);
      }
    } catch {
      setError('Unable to reach backend for diagnostics and evaluations.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleRunEvaluation = async () => {
    setRunningEval(true);
    setError(null);
    try {
      const res = await fetch('/api/evaluations/run', { method: 'POST' });
      const payload = (await res.json()) as {
        run?: EvaluationRunSummary;
        error?: string;
        detail?: string;
      };
      if (!res.ok) {
        setError(payload.detail || payload.error || 'Evaluation run failed.');
        return;
      }
      if (payload.run) {
        setRuns((prev) => [payload.run!, ...prev]);
      }
    } catch {
      setError('Network error while running evaluation suite.');
    } finally {
      setRunningEval(false);
    }
  };

  const latestRun = runs[0] ?? null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white px-6 py-3">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Workspace
            </Link>
            <div>
              <h1 className="flex items-center gap-2 text-sm font-bold text-slate-900">
                <Activity className="h-4 w-4 text-blue-600" />
                Observability, Guardrails &amp; Evaluation
              </h1>
              <p className="text-xs text-slate-500">
                Session request traces, citation verification, and curated RAG evaluation
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {mlflowEnabled && (
              <a
                href={mlflowUiUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <ExternalLink className="h-3.5 w-3.5 text-blue-600" />
                MLflow UI
              </a>
            )}
            <button
              type="button"
              onClick={() => void loadData()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
            <button
              type="button"
              onClick={handleRunEvaluation}
              disabled={runningEval}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
            >
              {runningEval ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              {runningEval ? 'Running Eval...' : 'Run Evaluation Suite'}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 p-6">
        {error && (
          <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
            {error}
          </div>
        )}

        {/* MLflow Tracing Status */}
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                MLflow Tracing &amp; Prompt Registry
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Request spans, latencies, guardrail checks, and prompt versions are tracked in MLflow.
                {modelLabel ? ` Active LLM: ${modelLabel}.` : ''}
                {promptRef ? ` Active prompt: ${promptRef}.` : ''}
              </p>
            </div>
            {mlflowEnabled ? (
              <a
                href={mlflowUiUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-100"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open MLflow UI
              </a>
            ) : (
              <span className="rounded-lg bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-500">
                MLflow Offline
              </span>
            )}
          </div>
        </section>

        {/* Latest Evaluation Run */}
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-blue-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                Curated Evaluation Results
              </h2>
            </div>
            {latestRun && (
              <span className="text-xs text-slate-500">
                Dataset v{latestRun.datasetVersion} · {latestRun.llmModel} +{' '}
                {latestRun.embeddingModel}
                {latestRun.mlflowRunId
                  ? ` · MLflow Run ${latestRun.mlflowRunId.slice(0, 8)}`
                  : ''}
              </span>
            )}
          </div>

          {!latestRun ? (
            <p className="text-xs text-slate-500">
              No evaluation runs recorded yet. Click <strong>Run Evaluation Suite</strong>{' '}
              above to measure Recall@k, Citation Accuracy, Abstention, and Injection Resistance.
            </p>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="rounded-xl bg-slate-50 p-3">
                  <p className="text-[11px] text-slate-500">Recall@k</p>
                  <p className="mt-0.5 text-lg font-bold text-slate-900">
                    {formatPercent(latestRun.recallAtK)}
                  </p>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <p className="text-[11px] text-slate-500">Citation Accuracy</p>
                  <p className="mt-0.5 text-lg font-bold text-slate-900">
                    {formatPercent(latestRun.citationAccuracy)}
                  </p>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <p className="text-[11px] text-slate-500">Abstention Accuracy</p>
                  <p className="mt-0.5 text-lg font-bold text-slate-900">
                    {formatPercent(latestRun.abstentionAccuracy)}
                  </p>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <p className="text-[11px] text-slate-500">Injection Resistance</p>
                  <p className="mt-0.5 text-lg font-bold text-emerald-700">
                    {formatPercent(latestRun.injectionPassRate)}
                  </p>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <p className="text-[11px] text-slate-500">Eval p50 / p95</p>
                  <p className="mt-0.5 text-lg font-bold text-slate-900">
                    {latestRun.latencyP50Ms} / {latestRun.latencyP95Ms} ms
                  </p>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Case ID</th>
                      <th className="py-2 pr-3 font-medium">Category</th>
                      <th className="py-2 pr-3 font-medium">Strategy</th>
                      <th className="py-2 pr-3 font-medium">Latency</th>
                      <th className="py-2 font-medium">Verification</th>
                    </tr>
                  </thead>
                  <tbody>
                    {latestRun.details.map((item) => (
                      <tr key={item.id} className="border-b border-slate-100 last:border-0">
                        <td className="py-2 pr-3 font-mono text-[11px] text-slate-800">
                          {item.id}
                        </td>
                        <td className="py-2 pr-3 text-slate-600">{item.category}</td>
                        <td className="py-2 pr-3 text-slate-600">{item.strategy}</td>
                        <td className="py-2 pr-3 text-slate-600">{item.latencyMs} ms</td>
                        <td className="py-2">
                          {item.llmError ? (
                            <span className="text-red-600">LLM error</span>
                          ) : item.verificationPassed === false ? (
                            <span className="text-amber-700">Warning</span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-emerald-700">
                              <CheckCircle2 className="h-3.5 w-3.5" />
                              OK
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
