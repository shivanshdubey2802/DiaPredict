import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Download, PlayCircle, PlusCircle } from 'lucide-react';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import type { ExperimentComparisonResponse, ReproducibilityVerifyResponse } from '../types/api';
import { formatFixed, formatMeanStd, formatSignedFixed } from '../utils/format';

export function ExperimentsPage() {
  const { data, loading, error, reload } = useAsync((signal) => api.getExperiments(signal), []);
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<ReproducibilityVerifyResponse | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  const [newSeed, setNewSeed] = useState(42);
  const [runningNew, setRunningNew] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const [expA, setExpA] = useState('');
  const [expB, setExpB] = useState('');
  const [compResult, setCompResult] = useState<ExperimentComparisonResponse | null>(null);

  useEffect(() => {
    const exps = data?.experiments;
    if (exps && exps.length > 0) {
      if (!expA) setExpA(exps[0].experiment_id);
      if (!expB) setExpB(exps[Math.min(1, exps.length - 1)].experiment_id);
    }
  }, [data, expA, expB]);

  useEffect(() => {
    if (!expA || !expB) return;
    const ctrl = new AbortController();
    api
      .compareExperiments(expA, expB, ctrl.signal)
      .then(setCompResult)
      .catch((err) => {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          setCompResult(null);
        }
      });
    return () => ctrl.abort();
  }, [expA, expB]);

  const handleVerify = async (experimentId?: string) => {
    setVerifying(true);
    setVerifyError(null);
    try {
      const res = await api.verifyReproducibility(experimentId);
      setVerifyResult(res);
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Verification failed');
    } finally {
      setVerifying(false);
    }
  };

  const handleRunNew = async () => {
    setRunningNew(true);
    setRunError(null);
    try {
      await api.runNewExperiment(newSeed, true);
      reload();
    } catch (err) {
      setRunError(err instanceof Error ? err.message : 'Failed to run experiment');
    } finally {
      setRunningNew(false);
    }
  };

  if (loading && !data) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to load experiments'} onRetry={reload} />;

  const fmtDelta = (v: number) => (v > 0 ? `+${v.toFixed(4)}` : v.toFixed(4));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Research Experiments</h1>
          <p className="mt-1 text-sm text-slate-600">
            Reproducible ML experiment registry, multi-experiment comparison, and empirical verification.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => void handleVerify()}
            disabled={verifying}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            <PlayCircle className="h-3.5 w-3.5" />
            {verifying ? 'Verifying...' : 'Verify Latest Reproducibility'}
          </button>
          <a
            href={api.exportExperimentsUrl('csv')}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export All CSV
          </a>
          <a
            href={api.exportExperimentsUrl('json')}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export All JSON
          </a>
        </div>
      </div>

      {/* Run & Log New Isolated Experiment */}
      <SectionCard
        title="Run &amp; Log Isolated Experiment"
        subtitle="Trains on training split only (5-fold CV) and saves to an isolated experiment directory without overwriting production models."
      >
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="font-semibold text-slate-700">Random Seed:</label>
          <input
            type="number"
            min={0}
            max={999999}
            value={newSeed}
            onChange={(e) => setNewSeed(Number(e.target.value))}
            className="w-28 rounded-md border border-slate-300 px-2.5 py-1.5 font-mono"
          />
          <button
            type="button"
            onClick={handleRunNew}
            disabled={runningNew}
            className="inline-flex items-center gap-1.5 rounded-md bg-teal-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
          >
            <PlusCircle className="h-3.5 w-3.5" />
            {runningNew ? 'Running Fast CV Experiment...' : 'Run & Log Experiment'}
          </button>
        </div>
        {runError && <p className="mt-2 text-xs text-rose-700">{runError}</p>}
      </SectionCard>

      {verifyError && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">{verifyError}</div>
      )}

      {verifyResult && (
        <SectionCard
          title={`Reproducibility Verification: ${verifyResult.experiment_id ?? ''}`}
          subtitle={`Verified at ${verifyResult.verified_at_utc} · Seed ${verifyResult.random_state}`}
        >
          <div className="mb-3 flex flex-wrap items-center gap-4 text-xs">
            <span className={`inline-flex items-center gap-1.5 font-semibold ${verifyResult.all_reproducible ? 'text-teal-800' : 'text-rose-800'}`}>
              {verifyResult.all_reproducible ? <CheckCircle2 className="h-4 w-4" /> : <AlertCircle className="h-4 w-4" />}
              {verifyResult.all_reproducible
                ? 'Verified: Dataset hash, environment, and refit metrics match saved experiment.'
                : 'Verification mismatch detected (see details below).'}
            </span>
            <span className="font-mono text-[11px] text-slate-600">
              Dataset Hash Match: <strong>{String(verifyResult.dataset_hash_match)}</strong> · Env Match:{' '}
              <strong>{String(verifyResult.env_match)}</strong>
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="px-2 py-2 font-medium">Saved Hyperparameters</th>
                  <th className="px-2 py-2 font-medium">Max |Δ Probability|</th>
                  <th className="px-2 py-2 font-medium">Δ ROC-AUC / Δ F1</th>
                  <th className="pl-2 py-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {verifyResult.checks.map((c) => (
                  <tr key={c.model}>
                    <td className="py-2 pr-3 font-medium text-slate-900">{c.model}</td>
                    <td className="px-2 py-2 font-mono text-[11px]">{JSON.stringify(c.best_params)}</td>
                    <td className="px-2 py-2 font-mono">{c.max_abs_prob_diff.toExponential(2)}</td>
                    <td className="px-2 py-2 font-mono text-[11px]">
                      {(c.metric_diffs?.roc_auc ?? 0).toFixed(6)} / {(c.metric_diffs?.f1 ?? 0).toFixed(6)}
                    </td>
                    <td className="pl-2 py-2">
                      <span
                        className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
                          c.reproduced ? 'bg-teal-50 text-teal-800' : 'bg-rose-50 text-rose-800'
                        }`}
                      >
                        {c.reproduced ? 'REPRODUCED' : 'DIFF'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}

      {/* Multi-Experiment Comparison */}
      {data.experiments.length >= 1 && (
        <SectionCard
          title="Compare Saved Experiments"
          subtitle="Select two experiment runs to inspect observed metric differences (does not imply statistical significance)"
          action={
            expA && expB ? (
              <div className="flex items-center gap-2">
                <a
                  href={api.compareExperimentsExportUrl(expA, expB, 'csv')}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-50"
                >
                  <Download className="h-3 w-3" />
                  Compare CSV
                </a>
                <a
                  href={api.compareExperimentsExportUrl(expA, expB, 'json')}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-50"
                >
                  <Download className="h-3 w-3" />
                  Compare JSON
                </a>
              </div>
            ) : null
          }
        >
          <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <div>
              <label className="block font-semibold text-slate-700">Experiment A (Baseline)</label>
              <select
                value={expA}
                onChange={(e) => setExpA(e.target.value)}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-[11px]"
              >
                {data.experiments.map((e) => (
                  <option key={e.experiment_id} value={e.experiment_id}>
                    {e.experiment_id}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block font-semibold text-slate-700">Experiment B (Comparison)</label>
              <select
                value={expB}
                onChange={(e) => setExpB(e.target.value)}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-[11px]"
              >
                {data.experiments.map((e) => (
                  <option key={e.experiment_id} value={e.experiment_id}>
                    {e.experiment_id}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {compResult && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Model</th>
                    <th className="px-2 py-2 font-medium">CV AUC (A → B)</th>
                    <th className="px-2 py-2 font-medium">Test AUC (Δ)</th>
                    <th className="px-2 py-2 font-medium">Recall (Δ)</th>
                    <th className="px-2 py-2 font-medium">Precision (Δ)</th>
                    <th className="px-2 py-2 font-medium">F1 (Δ)</th>
                    <th className="pl-2 py-2 font-medium">Accuracy (Δ)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {compResult.models.map((r) => (
                    <tr key={r.model}>
                      <td className="py-2 pr-3 font-medium text-slate-900">{r.model}</td>
                      <td className="px-2 py-2 font-mono text-[11px]">
                        {formatFixed(r.exp_a?.cv_roc_auc, 3)} → {formatFixed(r.exp_b?.cv_roc_auc, 3)}
                      </td>
                      <td className="px-2 py-2 font-mono text-[11px]">
                        {formatFixed(r.exp_b?.roc_auc, 3)} ({formatSignedFixed(r.delta_b_minus_a?.roc_auc, 4)})
                      </td>
                      <td className="px-2 py-2 font-mono text-[11px]">
                        {formatFixed(r.exp_b?.recall, 3)} ({formatSignedFixed(r.delta_b_minus_a?.recall, 4)})
                      </td>
                      <td className="px-2 py-2 font-mono text-[11px]">
                        {formatFixed(r.exp_b?.precision, 3)} ({formatSignedFixed(r.delta_b_minus_a?.precision, 4)})
                      </td>
                      <td className="px-2 py-2 font-mono text-[11px]">
                        {formatFixed(r.exp_b?.f1, 3)} ({formatSignedFixed(r.delta_b_minus_a?.f1, 4)})
                      </td>
                      <td className="pl-2 py-2 font-mono text-[11px]">
                        {formatFixed(r.exp_b?.accuracy, 3)} ({formatSignedFixed(r.delta_b_minus_a?.accuracy, 4)})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-2 text-[11px] text-slate-500">{compResult.note}</p>
            </div>
          )}
        </SectionCard>
      )}

      {data.experiments.map((exp) => (
        <SectionCard
          key={exp.experiment_id}
          title={`Experiment: ${exp.experiment_id}`}
          subtitle={`Timestamp: ${exp.timestamp_utc} · Seed: ${exp.random_state} · Split: ${exp.split.n_train}/${exp.split.n_test} (${exp.split.cv_folds}-fold CV)`}
          action={
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void handleVerify(exp.experiment_id)}
                className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-50"
              >
                Verify
              </button>
              <a
                href={api.exportExperimentsUrl('json', exp.experiment_id)}
                className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-50"
              >
                JSON
              </a>
              <a
                href={api.exportExperimentsUrl('csv', exp.experiment_id)}
                className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-50"
              >
                CSV
              </a>
            </div>
          }
        >
          <div className="mb-3 flex flex-wrap gap-4 font-mono text-[11px] text-slate-500">
            <span>Dataset SHA-256: {exp.dataset_sha256.slice(0, 16)}...</span>
            <span>Prep: {exp.preprocessing_version ?? 'v1'}</span>
            <span>Python: {exp.environment.python}</span>
            <span>scikit-learn: {exp.environment['scikit-learn']}</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="px-2 py-2 font-medium">Best Params</th>
                  <th className="px-2 py-2 font-medium">CV ROC-AUC</th>
                  <th className="px-2 py-2 font-medium">Test ROC-AUC</th>
                  <th className="px-2 py-2 font-medium">Test Recall</th>
                  <th className="px-2 py-2 font-medium">Test Prec</th>
                  <th className="px-2 py-2 font-medium">Test F1</th>
                  <th className="pl-2 py-2 font-medium">Artifact</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(exp.models).map(([name, m]) => (
                  <tr key={name}>
                    <td className="py-2 pr-3 font-medium text-slate-900">{name}</td>
                    <td className="px-2 py-2 font-mono text-[11px]">{JSON.stringify(m.best_params)}</td>
                    <td className="px-2 py-2 font-mono">
                      {formatMeanStd(m.cv_mean?.roc_auc, m.cv_std?.roc_auc, 3)}
                    </td>
                    <td className="px-2 py-2 font-mono font-semibold">{formatFixed(m.test_metrics?.roc_auc, 3)}</td>
                    <td className="px-2 py-2 font-mono">{formatFixed(m.test_metrics?.recall, 3)}</td>
                    <td className="px-2 py-2 font-mono">{formatFixed(m.test_metrics?.precision, 3)}</td>
                    <td className="px-2 py-2 font-mono">{formatFixed(m.test_metrics?.f1, 3)}</td>
                    <td className="pl-2 py-2 font-mono text-[10px] text-slate-500">
                      {exp.artifact_references?.[name] ?? m.file}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      ))}
    </div>
  );
}
