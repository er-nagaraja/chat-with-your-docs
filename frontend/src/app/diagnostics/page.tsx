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
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import type {
  EvaluationRunSummary,
  ObservabilitySummary,
} from '@/types/chat';

function formatPercent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export default function DiagnosticsPage() {
  const [summary, setSummary] = useState<ObservabilitySummary | null>(null);
  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [mlflowUiUrl, setMlflowUiUrl] = useState<string>('http://localhost:5000');
  const [mlflowEnabled, setMlflowEnabled] = useState<boolean>(false);
  const [loading, setLoading] = useState(true);
  const [runningEval, setRunningEval] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      await fetch('/api/session', { method: 'POST' });
      const [healthRes, obsRes, evalRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/observability/summary'),
        fetch('/api/evaluations'),
      ]);

      if (healthRes.ok) {
        const healthData = (await healthRes.json()) as {
          mlflow?: { enabled?: boolean; uiUrl?: string } | null;
        };
        if (healthData.mlflow?.uiUrl) {
          setMlflowUiUrl(healthData.mlflow.uiUrl);
        }
        setMlflowEnabled(Boolean(healthData.mlflow?.enabled));
      }

      if (!obsRes.ok) {
        const err = (await obsRes.json().catch(() => ({}))) as { error?: string };
        setError(err.error || 'Failed to load observability summary.');
      } else {
        const obsData = (await obsRes.json()) as ObservabilitySummary;
        setSummary(obsData);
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

        {/* Observability Summary Cards */}
        <section>
          <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
            Session Observability Metrics
          </h2>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs text-slate-500">Traced Requests</p>
              <p className="mt-1 text-2xl font-bold text-slate-900">
                {summary ? summary.totalRequests : '—'}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs text-slate-500">Verification Pass Rate</p>
              <p className="mt-1 text-2xl font-bold text-emerald-700">
                {summary ? formatPercent(summary.verificationPassRate) : '—'}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs text-slate-500">Latency p50</p>
              <p className="mt-1 text-2xl font-bold text-slate-900">
                {summary ? `${summary.latencyP50Ms} ms` : '—'}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs text-slate-500">Latency p95</p>
              <p className="mt-1 text-2xl font-bold text-slate-900">
                {summary ? `${summary.latencyP95Ms} ms` : '—'}
              </p>
            </div>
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

        {/* Recent Request Traces */}
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Recent Request Traces (Redacted)
          </h2>

          {!summary || summary.recentTraces.length === 0 ? (
            <p className="text-xs text-slate-500">
              No traces recorded in this session yet. Upload a document or ask a question in the workspace.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Correlation ID</th>
                    <th className="py-2 pr-3 font-medium">Endpoint</th>
                    <th className="py-2 pr-3 font-medium">Strategy</th>
                    <th className="py-2 pr-3 font-medium">Chunks</th>
                    <th className="py-2 pr-3 font-medium">Retr / LLM / Verify</th>
                    <th className="py-2 pr-3 font-medium">Total</th>
                    <th className="py-2 font-medium">Guardrail</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.recentTraces.map((trace) => (
                    <tr
                      key={`${trace.correlationId}-${trace.createdAt}`}
                      className="border-b border-slate-100 last:border-0"
                    >
                      <td className="py-2 pr-3 font-mono text-[11px] text-slate-600">
                        {trace.correlationId.slice(0, 8)}
                      </td>
                      <td className="py-2 pr-3 font-medium text-slate-800">
                        {trace.endpoint}
                      </td>
                      <td className="py-2 pr-3 text-slate-600">{trace.strategy}</td>
                      <td className="py-2 pr-3 text-slate-600">{trace.chunkCount}</td>
                      <td className="py-2 pr-3 text-slate-600">
                        {trace.retrievalMs} / {trace.llmMs} / {trace.verifyMs} ms
                      </td>
                      <td className="py-2 pr-3 font-medium text-slate-800">
                        {trace.totalMs} ms
                      </td>
                      <td className="py-2">
                        {trace.errorCategory ? (
                          <span className="inline-flex items-center gap-1 rounded bg-red-50 px-1.5 py-0.5 text-[11px] font-medium text-red-700">
                            {trace.errorCategory}
                          </span>
                        ) : trace.verificationPassed ? (
                          <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] font-medium text-emerald-700">
                            <ShieldCheck className="h-3 w-3" />
                            Verified
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                            <ShieldAlert className="h-3 w-3" />
                            Flagged
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
