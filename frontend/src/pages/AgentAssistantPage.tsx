import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Ban,
  BookOpen,
  Bot,
  CheckCircle2,
  Clock,
  Download,
  FileText,
  History,
  RotateCcw,
  Send,
  ShieldAlert,
  Terminal,
} from 'lucide-react';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api, API_BASE_URL } from '../services/api';
import type { AgentQueryResponse } from '../types/api';

const BASE_URL = API_BASE_URL;

const EXAMPLE_QUERIES = [
  'Analyse my dataset, compare all models, explain the best model, and generate a research report.',
  'Compare all three ML models.',
  'Explain an individual patient prediction and what-if sensitivity.',
  'Check missing values, invalid zeros, and outliers in my dataset.',
  'Compare historical experiments and suggest next experiments.',
  'Is my retinal image model trained?',
];

function statusBadgeClass(status: string) {
  if (status === 'completed' || status === 'ok') return 'bg-teal-50 text-teal-800 border-teal-200';
  if (status === 'blocked') return 'bg-rose-50 text-rose-800 border-rose-200';
  if (status === 'pending_confirmation' || status === 'training_required') return 'bg-amber-50 text-amber-900 border-amber-200';
  if (status === 'partial_failure' || status === 'failed' || status === 'error' || status === 'timeout' || status === 'unavailable') {
    return 'bg-rose-50 text-rose-800 border-rose-200';
  }
  return 'bg-slate-100 text-slate-700 border-slate-200';
}

export function AgentAssistantPage() {
  const infoQuery = useAsync((signal) => api.getAgentInfo(signal), []);
  const [query, setQuery] = useState('');
  const [lastQuery, setLastQuery] = useState('');
  const [running, setRunning] = useState(false);
  const [trainingModels, setTrainingModels] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<AgentQueryResponse[]>([]);
  const [activeIdx, setActiveIdx] = useState<number>(0);
  const [pendingConfirmQuery, setPendingConfirmQuery] = useState<string | null>(null);
  const runningRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const response = history[activeIdx] ?? null;

  const cancelQuery = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    runningRef.current = false;
    setRunning(false);
    setError('Agent execution cancelled. You can submit a new query.');
  };

  const handleTrainAndRetry = async (retryQuery: string) => {
    if (trainingModels || runningRef.current) return;
    setTrainingModels(true);
    setError(null);
    try {
      await api.trainActiveDataset(true);
      const readiness = await api.getReadiness();
      if (readiness.state !== 'ready' || !readiness.models_trained) {
        setError(
          `Training finished, but backend readiness is '${readiness.state}' (models_trained=${String(readiness.models_trained)}). Please retry training before running the assistant.`,
        );
        return;
      }
      await submitQuery(retryQuery);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model training failed.');
    } finally {
      setTrainingModels(false);
    }
  };

  const submitQuery = async (text: string, confirm = false, authToken?: string) => {
    const q = text.trim();
    if (!q || runningRef.current) return;
    runningRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    setQuery(q);
    setLastQuery(q);
    setRunning(true);
    setError(null);
    try {
      const res = await api.queryAgent(q, confirm, authToken, controller.signal);
      if (!res || typeof res !== 'object' || !res.audit_id) {
        throw new Error('Malformed response received from /api/agent/query.');
      }
      setHistory((prev) => [res, ...prev]);
      setActiveIdx(0);
      if (res.confirmation_required) {
        setPendingConfirmQuery(q);
      } else {
        setPendingConfirmQuery(null);
      }
      void infoQuery.reload();
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setError('Agent execution cancelled. You can submit a new query.');
      } else {
        setError(err instanceof Error ? err.message : 'Agent request failed');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      runningRef.current = false;
      setRunning(false);
    }
  };

  if (infoQuery.loading && !infoQuery.data) return <LoadingState />;
  if (infoQuery.error && !infoQuery.data) {
    return <ErrorState message={infoQuery.error} onRetry={infoQuery.reload} />;
  }

  const agents = infoQuery.data?.agents ?? [];
  const auditLog = infoQuery.data?.audit_log ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Agentic AI Research Assistant
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Tool-using multi-agent orchestrator with grounded RAG retrieval, execution timelines, backend authorization, and audit logging.
        </p>
      </div>

      {/* Explicit Confirmation Dialog for State-Changing Operations */}
      {pendingConfirmQuery && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="w-full max-w-md rounded-xl border border-slate-200 bg-white p-5 shadow-xl">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
              <ShieldAlert className="h-5 w-5 text-amber-600" />
              <span>Confirm State-Changing Operation</span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-700">
              The request <span className="font-mono font-semibold">"{pendingConfirmQuery}"</span> invokes a state-changing
              tool (<code className="rounded bg-slate-100 px-1">log_isolated_experiment</code>). It will run an isolated
              experiment and append to the registry without overwriting production models.
            </p>
            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setPendingConfirmQuery(null)}
                className="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={running}
                onClick={() => void submitQuery(pendingConfirmQuery, true, 'CONFIRMED_STATE_CHANGE')}
                className="rounded-md bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {running ? 'Executing...' : 'Confirm & Authorize'}
              </button>
            </div>
          </div>
        </div>
      )}

      <SectionCard
        title="Ask the Research Orchestrator"
        subtitle="Decomposes multi-step requests across specialized agents, executes authorized tools, retrieves grounded sources, and logs every action."
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submitQuery(query);
          }}
          className="flex flex-wrap items-start gap-2"
        >
          <textarea
            rows={2}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (!running && query.trim()) {
                  void submitQuery(query);
                }
              }
            }}
            placeholder="e.g., Analyse my dataset, compare all models, explain the best model, and generate a research report... (Enter to run, Shift+Enter for new line)"
            className="min-w-[260px] flex-1 resize-y rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
          />
          <div className="flex items-center gap-2">
            <button
              type="submit"
              disabled={running || !query.trim()}
              className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
              {running ? 'Executing Agents...' : 'Run Assistant'}
            </button>
            {running && (
              <button
                type="button"
                onClick={cancelQuery}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
              >
                Cancel
              </button>
            )}
          </div>
        </form>

        <div className="mt-3 flex flex-wrap gap-2">
          {EXAMPLE_QUERIES.map((q) => (
            <button
              key={q}
              type="button"
              disabled={running}
              onClick={() => void submitQuery(q)}
              className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-[11px] font-medium text-slate-700 hover:border-slate-400 hover:bg-slate-100 disabled:opacity-40"
            >
              {q}
            </button>
          ))}
        </div>

        {running && (
          <div className="mt-3 flex items-center justify-between rounded-md border border-teal-200 bg-teal-50/70 px-3 py-2 text-xs text-teal-900">
            <span>Executing specialized agents via POST /api/agent/query...</span>
            <span className="font-mono text-[11px]">Timeout: 55s</span>
          </div>
        )}

        {error && (
          <div className="mt-3 flex items-center justify-between rounded border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            <span>{error}</span>
            {lastQuery && (
              <button
                type="button"
                onClick={() => void submitQuery(lastQuery)}
                className="inline-flex items-center gap-1 rounded border border-rose-300 bg-white px-2.5 py-1 text-[11px] font-medium text-rose-800 hover:bg-rose-100"
              >
                <RotateCcw className="h-3 w-3" /> Retry
              </button>
            )}
          </div>
        )}
      </SectionCard>

      {history.length > 0 && (
        <SectionCard
          title="Conversation History"
          subtitle={`${history.length} turn${history.length === 1 ? '' : 's'} in this session`}
          action={
            <button
              type="button"
              onClick={() => {
                setHistory([]);
                setActiveIdx(0);
              }}
              className="text-xs font-medium text-slate-500 hover:text-slate-800"
            >
              Clear History
            </button>
          }
        >
          <div className="flex flex-wrap gap-2">
            {history.map((item, idx) => (
              <button
                key={item.audit_id}
                type="button"
                onClick={() => setActiveIdx(idx)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-left text-xs transition ${
                  idx === activeIdx
                    ? 'border-slate-900 bg-slate-900 text-white'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
                }`}
              >
                <History className="h-3 w-3 shrink-0" />
                <span className="max-w-[260px] truncate">{item.query}</span>
              </button>
            ))}
          </div>
        </SectionCard>
      )}

      {response && (
        <div className="space-y-6">
          <div className="space-y-1.5 rounded-lg border border-slate-200 bg-white px-4 py-3 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-slate-700">Execution Status:</span>
              <span className={`rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${statusBadgeClass(response.status)}`}>
                {response.status}
              </span>
              <span className="ml-2 font-semibold text-slate-700">Authorization:</span>
              <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-700">
                {response.authorization_status ?? 'verified'}
              </span>
              <span className="ml-auto font-mono text-[11px] text-slate-500">
                Executed: {String(response.executed ?? true)} · Audit: {response.audit_id}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-slate-100 pt-1.5 text-[11px] text-slate-700">
              <span>
                <strong className="text-slate-900">User Query:</strong> {response.query}
              </span>
              <span>
                <strong className="text-slate-900">Agents:</strong>{' '}
                {(response.selected_agents ?? []).join(', ') || 'Safety Guard'}
              </span>
            </div>
            {(response.status === 'partial_failure' ||
              response.status === 'failed' ||
              response.status === 'training_required' ||
              response.training_required) && (
              <div className="mt-1 flex flex-wrap items-center justify-between gap-2 rounded border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-900">
                <div>
                  <strong>
                    {response.training_required ? 'Model Training Required:' : 'Partial / Failed Execution:'}
                  </strong>{' '}
                  {response.concise_result || 'One or more tools could not complete.'}{' '}
                  {(response.training_required ||
                    (response.tool_trace ?? []).some((t) => t.error?.includes('Train models first'))) && (
                    <span>
                      {response.dataset_loaded === false
                        ? 'Load a dataset in Dataset Explorer first, then train models.'
                        : 'Train models on the active dataset and re-run this query.'}
                    </span>
                  )}
                </div>
                {response.training_required && response.dataset_loaded !== false && (
                  <button
                    type="button"
                    disabled={trainingModels || running}
                    onClick={() => void handleTrainAndRetry(response.query)}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                  >
                    {trainingModels ? 'Waking & Training Models...' : 'Train Models Now'}
                  </button>
                )}
              </div>
            )}
          </div>

          {response.execution_timeline && response.execution_timeline.length > 0 && (
            <SectionCard title="Agent Execution Timeline" subtitle="Controlled sequential delegation across specialized agents">
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3 lg:grid-cols-5">
                {response.execution_timeline.map((st) => (
                  <div key={st.step} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                    <div className="flex items-center justify-between font-mono text-[10px] text-slate-500">
                      <span>STEP {st.step}</span>
                      <span className={`rounded border px-1.5 py-0.5 font-semibold ${statusBadgeClass(st.status)}`}>
                        {st.status}
                      </span>
                    </div>
                    <div className="mt-1 font-semibold text-slate-900">{st.agent}</div>
                    <div className="mt-1 font-mono text-[10px] text-slate-600">{st.tools.join(', ')}</div>
                    <div className="mt-1 font-mono text-[10px] text-slate-400">{st.duration_ms} ms</div>
                  </div>
                ))}
              </div>
            </SectionCard>
          )}

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <SectionCard
              title="Synthesized Explanation"
              subtitle={`Mode: ${response.llm_mode} · Agents: ${(response.selected_agents ?? []).join(', ') || 'Safety Guard'}`}
            >
              <div className="whitespace-pre-line text-xs leading-relaxed text-slate-800">
                {response.synthesized_explanation || response.concise_result || 'No explanation returned.'}
              </div>
              {response.follow_up_questions && response.follow_up_questions.length > 0 && (
                <div className="mt-4 border-t border-slate-100 pt-3">
                  <div className="mb-1.5 text-[11px] font-semibold text-slate-600">Suggested Follow-up Questions:</div>
                  <div className="flex flex-wrap gap-1.5">
                    {response.follow_up_questions.map((fq) => (
                      <button
                        key={fq}
                        type="button"
                        onClick={() => void submitQuery(fq)}
                        className="rounded-full border border-teal-200 bg-teal-50/70 px-2.5 py-1 text-[11px] font-medium text-teal-900 hover:bg-teal-100"
                      >
                        {fq}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </SectionCard>

            <SectionCard title="Tool Execution Trace" subtitle="Verified backend tool invocations & permissions">
              {(response.tool_trace ?? []).length === 0 ? (
                <p className="text-xs text-slate-500">No backend tools were executed.</p>
              ) : (
                <div className="space-y-2">
                  {(response.tool_trace ?? []).map((t, idx) => (
                    <div
                      key={idx}
                      className="flex items-start justify-between gap-3 rounded border border-slate-200 bg-slate-50 px-3 py-2 text-xs"
                    >
                      <div className="min-w-0 flex-1">
                        <div>
                          <span className="font-semibold text-slate-900">{t.tool}</span>
                          <span className="ml-2 text-[11px] text-slate-500">({t.agent})</span>
                          {t.permission && (
                            <span className="ml-2 rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                              {t.permission}
                            </span>
                          )}
                        </div>
                        {t.error && (
                          <div className="mt-1 rounded bg-rose-50 px-2 py-1 text-[11px] text-rose-800">{t.error}</div>
                        )}
                      </div>
                      <div className="flex items-center gap-2 font-mono text-[11px]">
                        <span className="text-slate-500">{t.duration_ms} ms</span>
                        {t.status === 'ok' ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-teal-700" />
                        ) : t.status === 'blocked' ? (
                          <Ban className="h-3.5 w-3.5 text-rose-700" />
                        ) : (
                          <AlertCircle className="h-3.5 w-3.5 text-rose-700" />
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </SectionCard>
          </div>

          {response.rag_sources && response.rag_sources.length > 0 && (
            <SectionCard
              title="Grounded Sources &amp; Experiment References (RAG)"
              subtitle="Retrieved from local Model Card, Dataset Provenance, and Experiment Registry"
            >
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {response.rag_sources.map((src) => (
                  <div key={src.doc_id} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900">
                        <BookOpen className="h-3.5 w-3.5 text-teal-700" />
                        {src.title}
                      </span>
                      <span className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                        {src.source_type}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{src.snippet}</p>
                    <div className="mt-1.5 font-mono text-[10px] text-slate-500">
                      ID: {src.doc_id} · Score: {src.relevance_score}
                    </div>
                  </div>
                ))}
              </div>
            </SectionCard>
          )}

          {response.report_preview && (
            <SectionCard
              title={response.report_preview.title}
              subtitle={`Experiment: ${response.report_preview.experiment_id} · Dataset: ${response.report_preview.dataset_id}`}
              action={
                <div className="flex flex-wrap gap-2">
                  <a
                    href={`${BASE_URL}${response.report_preview.export_links.csv_report}`}
                    className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" /> CSV
                  </a>
                  <a
                    href={`${BASE_URL}${response.report_preview.export_links.pdf_report}`}
                    className="inline-flex items-center gap-1 rounded bg-slate-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-slate-800"
                  >
                    <FileText className="h-3 w-3" /> PDF
                  </a>
                </div>
              }
            >
              <pre className="max-h-72 overflow-auto whitespace-pre-wrap rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-800">
                {response.report_preview.markdown}
              </pre>
            </SectionCard>
          )}

          <SectionCard
            title="Retrieved Measurements (Raw Tool Outputs)"
            subtitle="Direct JSON outputs from DiaPredict Python services (separated from synthesized text)"
          >
            <pre className="max-h-72 overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-[11px] text-slate-100">
              {JSON.stringify(response.retrieved_measurements, null, 2)}
            </pre>
          </SectionCard>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Registered Specialized Agents" subtitle="Domain agents and their callable backend tools">
          <div className="space-y-3">
            {agents.map((a) => (
              <div key={a.agent} className="rounded-lg border border-slate-200 p-3 text-xs">
                <div className="flex items-center gap-1.5 font-semibold text-slate-900">
                  <Bot className="h-3.5 w-3.5 text-teal-700" />
                  <span>{a.agent}</span>
                </div>
                <p className="mt-1 text-slate-600">{a.description}</p>
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {a.tools.map((t) => (
                    <span
                      key={t}
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        t === 'log_isolated_experiment'
                          ? 'bg-amber-100 text-amber-900'
                          : 'bg-slate-100 text-slate-700'
                      }`}
                    >
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Orchestrator Audit Log" subtitle="Distinguishes completed, blocked, pending, and failed requests">
          {auditLog.length === 0 ? (
            <p className="text-xs text-slate-500">No queries recorded yet.</p>
          ) : (
            <div className="max-h-96 space-y-2 overflow-y-auto">
              {auditLog.map((item) => (
                <div key={item.audit_id} className="rounded border border-slate-200 bg-slate-50/70 p-2.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-slate-500">
                    <span>{item.audit_id}</span>
                    <span className={`rounded border px-1.5 py-0.5 font-semibold ${statusBadgeClass(item.status)}`}>
                      {item.status}
                    </span>
                    <span>{item.timestamp_utc}</span>
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 font-medium text-slate-900">
                    {item.status === 'pending_confirmation' ? (
                      <Clock className="h-3 w-3 shrink-0 text-amber-600" />
                    ) : (
                      <Terminal className="h-3 w-3 shrink-0 text-slate-500" />
                    )}
                    <span>{item.query}</span>
                  </div>
                  <div className="mt-1 text-[10px] text-slate-600">
                    Auth: {item.authorization_status ?? 'n/a'} · Executed: {String(item.executed ?? true)} ·{' '}
                    {item.concise_result ?? `Tools: ${item.tool_trace.map((t) => t.tool).join(', ') || 'none'}`}
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
}
