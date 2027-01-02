import type {
  AuthResponse,
  AuthUser,
  DatasetExplorerResponse,
  DatasetStatusResponse,
  DriftResponse,
  EfficiencyResponse,
  ExperimentComparisonResponse,
  ExperimentRecord,
  GlobalExplainResponse,
  HealthAnalyticsResponse,
  LocalExplainResponse,
  ModelCardResponse,
  ModelEvaluateResponse,
  OverviewResponse,
  PatientPayload,
  PredictResponse,
  ReproducibilityVerifyResponse,
  ResearchProfileResponse,
  RobustnessResponse,
  TestRecordsResponse,
  UncertaintyResponse,
  VisionEvaluationResponse,
  VisionPredictResponse,
  VisionRobustnessResponse,
  VisionStatusResponse,
  VisionTrainingStatusResponse,
  AgentAuditEntry,
  AgentInfoItem,
  AgentQueryResponse,
  BackendReadinessResponse,
} from '../types/api';

export const API_BASE_URL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000';
const BASE_URL = API_BASE_URL;
const LEGACY_AUTH_TOKEN_KEY = 'diapredict_token';

// Keep auth token strictly in memory so browser refreshes never auto-restore a session.
let memoryAuthToken: string | null = null;
try {
  window.localStorage.removeItem(LEGACY_AUTH_TOKEN_KEY);
  window.sessionStorage.removeItem(LEGACY_AUTH_TOKEN_KEY);
} catch {
  // ignore storage errors
}

export function getAuthToken(): string | null {
  return memoryAuthToken;
}

export function setAuthToken(token: string | null): void {
  memoryAuthToken = token || null;
  try {
    window.localStorage.removeItem(LEGACY_AUTH_TOKEN_KEY);
    window.sessionStorage.removeItem(LEGACY_AUTH_TOKEN_KEY);
  } catch {
    // ignore storage errors
  }
}

export class ApiError extends Error {
  status: number;
  details?: string[];

  constructor(message: string, status: number, details?: string[]) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

const _inflightGets = new Map<string, Promise<unknown>>();

async function request<T>(path: string, options?: RequestInit, timeoutMs = 65000, _attempt = 0): Promise<T> {
  const token = getAuthToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };
  const isIdempotentGet = !options?.method || options.method.toUpperCase() === 'GET';
  const maxRetries = isIdempotentGet ? 3 : 0;

  if (isIdempotentGet && _attempt === 0 && !options?.signal) {
    const dedupKey = `${path}::${token ?? ''}`;
    const existing = _inflightGets.get(dedupKey);
    if (existing) return existing as Promise<T>;
    const p = request<T>(path, options, timeoutMs, 1).finally(() => {
      _inflightGets.delete(dedupKey);
    });
    _inflightGets.set(dedupKey, p);
    return p;
  }

  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const externalSignal = options?.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      window.clearTimeout(timer);
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  let res: Response;
  try {
    res = await fetch(`${BASE_URL}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        ...headers,
        ...(options?.headers as Record<string, string> | undefined),
      },
    });
  } catch (err) {
    if (timedOut) {
      throw new ApiError(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s. Render free-tier instances may be waking up—please retry.`,
        408,
      );
    }
    if (err instanceof TypeError) {
      if (_attempt <= maxRetries && isIdempotentGet && !externalSignal?.aborted) {
        const delayMs = 2000 * Math.pow(2, Math.max(0, _attempt - 1));
        await new Promise((r) => window.setTimeout(r, Math.min(delayMs, 6000)));
        return request<T>(path, options, timeoutMs, _attempt + 1);
      }
      throw new ApiError(
        `Cannot reach FastAPI backend at ${BASE_URL}. Ensure the backend service is running and reachable, then retry.`,
        0,
      );
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
  }

  if (!res.ok && _attempt <= maxRetries && isIdempotentGet && (res.status === 502 || res.status === 503 || res.status === 504) && !externalSignal?.aborted) {
    const delayMs = 2000 * Math.pow(2, Math.max(0, _attempt - 1));
    await new Promise((r) => window.setTimeout(r, Math.min(delayMs, 6000)));
    return request<T>(path, options, timeoutMs, _attempt + 1);
  }

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    let details: string[] | undefined;
    try {
      const body = await res.json();
      if (body?.detail?.errors && Array.isArray(body.detail.errors)) {
        details = body.detail.errors;
        message = body.detail.errors.join('; ');
      } else if (typeof body?.detail === 'string') {
        message = body.detail;
      }
    } catch {
      // ignore json parse error
    }
    throw new ApiError(message, res.status, details);
  }
  return res.json() as Promise<T>;
}

export const api = {
  register: (email: string, password: string, fullName: string) =>
    request<AuthResponse>('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, password, full_name: fullName }),
    }),
  login: (email: string, password: string) =>
    request<AuthResponse>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),
  getMe: () => request<{ user: AuthUser }>('/api/auth/me'),
  logout: () => request<{ logged_out: boolean }>('/api/auth/logout', { method: 'POST' }),
  getOverview: (signal?: AbortSignal) => request<OverviewResponse>('/api/overview', { signal }),
  getDatasetStatus: (signal?: AbortSignal) => request<DatasetStatusResponse>('/api/dataset/status', { signal }),
  uploadDataset: async (file: File, targetColumn = 'Outcome'): Promise<DatasetStatusResponse> => {
    const form = new FormData();
    form.append('file', file);
    form.append('target_column', targetColumn);
    const token = getAuthToken();
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 60000);
    let res: Response;
    try {
      res = await fetch(`${BASE_URL}/api/dataset/upload`, {
        method: 'POST',
        body: form,
        signal: controller.signal,
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw new ApiError('CSV upload timed out after 60s. Check backend status and retry.', 408);
      }
      throw err;
    } finally {
      window.clearTimeout(timer);
    }
    if (!res.ok) {
      let msg = `Upload failed (${res.status})`;
      try {
        const body = await res.json();
        if (typeof body?.detail === 'string') {
          msg = body.detail;
        } else if (Array.isArray(body?.detail)) {
          msg = body.detail.map((d: { msg?: string }) => d?.msg || JSON.stringify(d)).join('; ');
        }
      } catch {
        // ignore
      }
      throw new ApiError(msg, res.status);
    }
    return res.json() as Promise<DatasetStatusResponse>;
  },
  clearDataset: () => request<DatasetStatusResponse>('/api/dataset/clear', { method: 'POST' }),
  loadSampleDataset: () => request<DatasetStatusResponse>('/api/dataset/load-sample', { method: 'POST' }, 15000),
  loadBrfssDataset: () => request<DatasetStatusResponse>('/api/dataset/load-brfss', { method: 'POST' }, 180000),
  getReadiness: (signal?: AbortSignal) => request<BackendReadinessResponse>('/api/ready', { signal }, 25000),
  waitForBackendReady: async (opts?: { maxAttempts?: number; signal?: AbortSignal }): Promise<BackendReadinessResponse> => {
    const maxAttempts = opts?.maxAttempts ?? 4;
    let lastErr: unknown = null;
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      if (opts?.signal?.aborted) {
        throw new ApiError('Backend readiness check cancelled.', 499);
      }
      try {
        const res = await request<BackendReadinessResponse>('/api/ready', { signal: opts?.signal }, 25000);
        if (res.state === 'unavailable') {
          throw new ApiError('FastAPI backend reported unavailable state.', 503);
        }
        if (res.state === 'ready' || res.state === 'training_required') {
          return res;
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 503 && err.message.includes('unavailable')) {
          throw err;
        }
        lastErr = err;
      }
      if (attempt < maxAttempts - 1) {
        const delayMs = Math.min(2000 * (attempt + 1), 6000);
        await new Promise((r) => window.setTimeout(r, delayMs));
      }
    }
    throw lastErr instanceof Error
      ? lastErr
      : new ApiError(`Cannot reach FastAPI backend at ${BASE_URL}. Please retry after cold start.`, 0);
  },
  trainActiveDataset: async (fast = true) => {
    await api.waitForBackendReady();
    return request<DatasetStatusResponse & { n_train: number; n_test: number }>(
      `/api/dataset/train?fast=${fast}`,
      {
        method: 'POST',
      },
      180000,
    );
  },
  getDatasetExplorer: (params: { feature?: string; outcome: string; limit: number; offset: number }, signal?: AbortSignal) => {
    const q = new URLSearchParams({
      outcome: params.outcome,
      limit: String(params.limit),
      offset: String(params.offset),
    });
    if (params.feature) q.set('feature', params.feature);
    return request<DatasetExplorerResponse>(`/api/dataset/explorer?${q.toString()}`, { signal });
  },
  getAnalytics: (signal?: AbortSignal) => request<HealthAnalyticsResponse>('/api/analytics', { signal }),
  evaluateModels: (threshold: number, signal?: AbortSignal) =>
    request<ModelEvaluateResponse>(`/api/models/evaluate?threshold=${threshold}`, { signal }, 90000),
  predict: (patient: PatientPayload, modelName: string, threshold: number) =>
    request<PredictResponse>('/api/predict', {
      method: 'POST',
      body: JSON.stringify({ patient, model_name: modelName, threshold }),
    }),
  getPredictSchema: (signal?: AbortSignal) =>
    request<{
      status: string;
      is_pima: boolean;
      dataset_name?: string;
      target?: string;
      features: string[];
      models: string[];
      ranges: Record<string, { min: number; max: number; median: number }>;
    }>('/api/predict/schema', { signal }),
  predictDynamic: (values: Record<string, number>, modelName: string, threshold: number) =>
    request<PredictResponse>('/api/predict/dynamic', {
      method: 'POST',
      body: JSON.stringify({ values, model_name: modelName, threshold }),
    }),
  getGlobalExplain: (modelName: string, nRepeats: number, signal?: AbortSignal) =>
    request<GlobalExplainResponse>(
      `/api/explainability/global?model_name=${encodeURIComponent(modelName)}&n_repeats=${nRepeats}`,
      { signal },
    ),
  getLrCoefficients: (signal?: AbortSignal) =>
    request<{
      dataset_id?: string | null;
      dataset_name?: string | null;
      lr_coefficients: GlobalExplainResponse['lr_coefficients'];
    }>('/api/explainability/coefficients', { signal }),
  getTestRecords: (limit = 30, signal?: AbortSignal) =>
    request<TestRecordsResponse>(`/api/explainability/test-records?limit=${limit}`, { signal }),
  getLocalExplain: (params: {
    patient: Record<string, number | null>;
    model_name: string;
    threshold: number;
    what_if_feature: string;
  }, signal?: AbortSignal) =>
    request<LocalExplainResponse>('/api/explainability/local', {
      method: 'POST',
      body: JSON.stringify(params),
      signal,
    }),
  getModelCard: (signal?: AbortSignal) => request<ModelCardResponse>('/api/model-card', { signal }),
  modelCardExportUrl: (format: 'json' | 'pdf') => `${BASE_URL}/api/model-card/export?format=${format}`,
  getResearchProfile: (signal?: AbortSignal) => request<ResearchProfileResponse>('/api/research-profile', { signal }),
  researchProfileExportUrl: (format: 'json' | 'pdf') => `${BASE_URL}/api/research-profile/export?format=${format}`,
  exportUrl: (format: 'csv' | 'pdf') => `${BASE_URL}/api/report/export?format=${format}`,
  getRobustness: (
    params: { threshold: number; nSeeds: number; noiseLevels: string; missingRates: string },
    signal?: AbortSignal,
  ) =>
    request<RobustnessResponse>(
      `/api/robustness?threshold=${params.threshold}&n_seeds=${params.nSeeds}&noise_levels=${encodeURIComponent(params.noiseLevels)}&missing_rates=${encodeURIComponent(params.missingRates)}`,
      { signal },
    ),
  robustnessExportUrl: (
    format: 'csv' | 'json',
    params: { threshold: number; nSeeds: number; noiseLevels: string; missingRates: string },
  ) =>
    `${BASE_URL}/api/robustness/export?format=${format}&threshold=${params.threshold}&n_seeds=${params.nSeeds}&noise_levels=${encodeURIComponent(params.noiseLevels)}&missing_rates=${encodeURIComponent(params.missingRates)}`,
  getEfficiency: (
    params: { refresh?: boolean; warmupRuns?: number; singleRuns?: number; batchRuns?: number } = {},
    signal?: AbortSignal,
  ) =>
    request<EfficiencyResponse>(
      `/api/efficiency?refresh=${Boolean(params.refresh)}&warmup_runs=${params.warmupRuns ?? 5}&single_runs=${params.singleRuns ?? 40}&batch_runs=${params.batchRuns ?? 20}`,
      { signal },
    ),
  efficiencyExportUrl: (
    format: 'csv' | 'json',
    params: { warmupRuns?: number; singleRuns?: number; batchRuns?: number } = {},
  ) =>
    `${BASE_URL}/api/efficiency/export?format=${format}&warmup_runs=${params.warmupRuns ?? 5}&single_runs=${params.singleRuns ?? 40}&batch_runs=${params.batchRuns ?? 20}`,
  getUncertainty: (band = 0.1, signal?: AbortSignal) =>
    request<UncertaintyResponse>(`/api/explainability/uncertainty?band=${band}`, { signal }),
  getExperiments: (signal?: AbortSignal) => request<{ experiments: ExperimentRecord[] }>('/api/experiments', { signal }),
  runNewExperiment: (seed = 42, fastMode = true) =>
    request<{ experiment: ExperimentRecord }>(`/api/experiments/run?seed=${seed}&fast_mode=${fastMode}`, {
      method: 'POST',
    }),
  compareExperiments: (expA: string, expB: string, signal?: AbortSignal) =>
    request<ExperimentComparisonResponse>(
      `/api/experiments/compare?exp_a=${encodeURIComponent(expA)}&exp_b=${encodeURIComponent(expB)}`,
      { signal },
    ),
  compareExperimentsExportUrl: (expA: string, expB: string, format: 'csv' | 'json') =>
    `${BASE_URL}/api/experiments/compare/export?exp_a=${encodeURIComponent(expA)}&exp_b=${encodeURIComponent(expB)}&format=${format}`,
  verifyReproducibility: (experimentId?: string) =>
    request<ReproducibilityVerifyResponse>(
      experimentId ? `/api/experiments/verify?experiment_id=${encodeURIComponent(experimentId)}` : '/api/experiments/verify',
      { method: 'POST' },
    ),
  exportExperimentsUrl: (format: 'json' | 'csv' = 'json', experimentId?: string) =>
    `${BASE_URL}/api/experiments/export?format=${format}${experimentId ? `&experiment_id=${encodeURIComponent(experimentId)}` : ''}`,
  getBaselineDrift: (
    params: { referencePreset?: 'train' | 'full'; psiModerate?: number; psiSignificant?: number; ksAlpha?: number } = {},
    signal?: AbortSignal,
  ) =>
    request<DriftResponse>(
      `/api/drift/baseline?reference_preset=${params.referencePreset ?? 'train'}&psi_moderate=${params.psiModerate ?? 0.1}&psi_significant=${params.psiSignificant ?? 0.25}&ks_alpha=${params.ksAlpha ?? 0.05}`,
      { signal },
    ),
  analyzeDrift: async (
    comparisonFile: File,
    referenceFile?: File | null,
    params: { referencePreset?: 'train' | 'full'; psiModerate?: number; psiSignificant?: number; ksAlpha?: number } = {},
  ): Promise<DriftResponse> => {
    const form = new FormData();
    form.append('comparison_file', comparisonFile);
    if (referenceFile) {
      form.append('reference_file', referenceFile);
    }
    const qs = `reference_preset=${params.referencePreset ?? 'train'}&psi_moderate=${params.psiModerate ?? 0.1}&psi_significant=${params.psiSignificant ?? 0.25}&ks_alpha=${params.ksAlpha ?? 0.05}`;
    const res = await fetch(`${BASE_URL}/api/drift/analyze?${qs}`, { method: 'POST', body: form });
    if (!res.ok) {
      let msg = `Drift analysis failed (${res.status})`;
      try {
        const body = await res.json();
        if (typeof body?.detail === 'string') msg = body.detail;
      } catch {
        // ignore
      }
      throw new ApiError(msg, res.status);
    }
    return res.json() as Promise<DriftResponse>;
  },
  driftExportUrl: (
    format: 'csv' | 'json',
    params: { referencePreset?: 'train' | 'full'; psiModerate?: number; psiSignificant?: number; ksAlpha?: number } = {},
  ) =>
    `${BASE_URL}/api/drift/export?format=${format}&reference_preset=${params.referencePreset ?? 'train'}&psi_moderate=${params.psiModerate ?? 0.1}&psi_significant=${params.psiSignificant ?? 0.25}&ks_alpha=${params.ksAlpha ?? 0.05}`,
  getVisionStatus: (signal?: AbortSignal) => request<VisionStatusResponse>('/api/vision/status', { signal }),
  compareVisionExperiments: (expA: string, expB: string) =>
    request<{
      exp_a: VisionEvaluationResponse;
      exp_b: VisionEvaluationResponse;
      test_metric_deltas_b_minus_a: Record<string, number | null>;
    }>(`/api/vision/experiments/compare?exp_a=${encodeURIComponent(expA)}&exp_b=${encodeURIComponent(expB)}`),
  predictVisionImage: async (file: File): Promise<VisionPredictResponse> => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${BASE_URL}/api/vision/predict`, { method: 'POST', body: form });
    if (!res.ok) {
      let msg = `Vision request failed (${res.status})`;
      try {
        const body = await res.json();
        if (typeof body?.detail === 'string') msg = body.detail;
      } catch {
        // ignore
      }
      throw new ApiError(msg, res.status);
    }
    return res.json() as Promise<VisionPredictResponse>;
  },
  runVisionRobustness: async (file: File): Promise<VisionRobustnessResponse> => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${BASE_URL}/api/vision/robustness`, { method: 'POST', body: form });
    if (!res.ok) throw new ApiError(`Vision robustness failed (${res.status})`, res.status);
    return res.json() as Promise<VisionRobustnessResponse>;
  },
  getVisionEvaluation: () => request<VisionEvaluationResponse>('/api/vision/evaluation'),
  getVisionExperiments: () => request<{ status: string; experiments: VisionEvaluationResponse[] }>('/api/vision/experiments'),
  getVisionTrainingStatus: (signal?: AbortSignal) =>
    request<VisionTrainingStatusResponse>('/api/vision/training-status', { signal }),
  setVisionDatasetPath: (datasetDir: string) =>
    request<{ dataset: VisionStatusResponse['dataset'] }>('/api/vision/dataset-path', {
      method: 'POST',
      body: JSON.stringify({ dataset_dir: datasetDir }),
    }),
  browseVisionFolder: () =>
    request<{ cancelled: boolean; dataset?: VisionStatusResponse['dataset'] }>('/api/vision/browse-folder', {
      method: 'POST',
    }),
  resolveLocalVisionFolder: (folderName: string, candidatePath?: string) =>
    request<{
      matched: boolean;
      resolved_path: string | null;
      message?: string;
      dataset?: VisionStatusResponse['dataset'];
    }>('/api/vision/resolve-local-folder', {
      method: 'POST',
      body: JSON.stringify({ folder_name: folderName, candidate_path: candidatePath || null }),
    }),
  getVisionSampleImages: (limit = 4) =>
    request<{ samples: import('../types/api').VisionSampleImage[]; dataset_dir: string }>(
      `/api/vision/sample-images?limit=${limit}`,
    ),
  getVisionIntegrityReport: () =>
    request<import('../types/api').VisionIntegrityReportResponse>('/api/vision/integrity-report'),
  startVisionTraining: (opts: {
    epochs?: number;
    batch_size?: number;
    lr?: number;
    seed?: number;
    cpu_lite?: boolean;
    smoke_test?: boolean;
  } = {}) =>
    request<{ started: boolean }>('/api/vision/train', {
      method: 'POST',
      body: JSON.stringify({
        epochs: opts.epochs ?? 5,
        batch_size: opts.batch_size ?? 16,
        lr: opts.lr ?? 3e-4,
        seed: opts.seed ?? 42,
        cpu_lite: opts.cpu_lite ?? true,
        smoke_test: opts.smoke_test ?? false,
      }),
    }),
  exportVisionExperimentsUrl: () => `${BASE_URL}/api/vision/experiments/export`,
  getAgentInfo: (signal?: AbortSignal) =>
    request<{ agents: AgentInfoItem[]; audit_log: AgentAuditEntry[] }>('/api/agent/info', { signal }),
  queryAgent: async (query: string, confirm = false, authorizationToken?: string, signal?: AbortSignal) => {
    try {
      return await request<AgentQueryResponse>(
        '/api/agent/query',
        {
          method: 'POST',
          body: JSON.stringify({ query, confirm, authorization_token: authorizationToken ?? null }),
          signal,
        },
        55000,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw new ApiError('Agent request cancelled.', 499);
      }
      throw err;
    }
  },
};
