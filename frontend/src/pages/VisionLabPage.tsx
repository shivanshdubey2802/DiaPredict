import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Download, Eye, FolderOpen, FolderSearch, Loader2, PlayCircle, RefreshCw, Upload, XCircle } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ErrorState, LoadingState, MetricCard, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed, formatSignedFixed } from '../utils/format';
import {
  SYNTHETIC_CLASS_COUNTS,
  SYNTHETIC_DEMO_DISCLAIMER,
  SYNTHETIC_EVAL_RESPONSE,
  SYNTHETIC_PREDICT_RESPONSE,
  SYNTHETIC_REQUIRED_ITEMS,
  SYNTHETIC_ROBUSTNESS_RESPONSE,
  SYNTHETIC_SAMPLES,
  SYNTHETIC_TRAINING_STATUS,
} from '../data/visionSyntheticDemo';
import type {
  VisionExperimentCompareResponse,
  VisionIntegrityReportResponse,
  VisionPredictResponse,
  VisionRobustnessResponse,
  VisionSampleImage,
} from '../types/api';

interface BrowserScanSummary {
  folderName: string;
  requiredItems: Array<{ name: string; present: boolean; count: number; kind: string }>;
  classCounts: Record<string, number>;
  samples: VisionSampleImage[];
  backendMatched: boolean;
}

const DR_LABEL_MAP: Record<string, string> = {
  '0': 'No DR',
  '1': 'Mild',
  '2': 'Moderate',
  '3': 'Severe',
  '4': 'Proliferative DR',
};

export function VisionLabPage() {
  const [tab, setTab] = useState<'overview' | 'predict' | 'evaluation' | 'robustness' | 'experiments'>('overview');
  const [demoMode, setDemoMode] = useState(false);
  const statusQuery = useAsync((signal) => api.getVisionStatus(signal), []);
  const evalQuery = useAsync((signal) => api.getVisionEvaluation(), []);
  const expQuery = useAsync((signal) => api.getVisionExperiments(), []);
  const trainQuery = useAsync((signal) => api.getVisionTrainingStatus(signal), []);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [clientFileError, setClientFileError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [predictRes, setPredictRes] = useState<VisionPredictResponse | null>(null);
  const [robRes, setRobRes] = useState<VisionRobustnessResponse | null>(null);

  const [datasetPathInput, setDatasetPathInput] = useState('');
  const [datasetBusy, setDatasetBusy] = useState(false);
  const [datasetNotice, setDatasetNotice] = useState<{ kind: 'success' | 'info' | 'warning'; text: string } | null>(null);
  const [datasetActionErr, setDatasetActionErr] = useState<string | null>(null);
  const [browserScan, setBrowserScan] = useState<BrowserScanSummary | null>(null);
  const [backendSamples, setBackendSamples] = useState<VisionSampleImage[]>([]);
  const [integrityReport, setIntegrityReport] = useState<VisionIntegrityReportResponse | null>(null);
  const [integrityBusy, setIntegrityBusy] = useState(false);
  const [trainMode, setTrainMode] = useState<'smoke' | 'cpu_lite' | 'full'>('smoke');
  const [trainEpochs, setTrainEpochs] = useState(2);
  const [trainBatchSize, setTrainBatchSize] = useState(8);
  const [trainLr, setTrainLr] = useState(0.0003);
  const [trainSeed, setTrainSeed] = useState(42);
  const [trainActionErr, setTrainActionErr] = useState<string | null>(null);
  const [expA, setExpA] = useState('');
  const [expB, setExpB] = useState('');
  const [compareRes, setCompareRes] = useState<VisionExperimentCompareResponse | null>(null);
  const [compareErr, setCompareErr] = useState<string | null>(null);

  useEffect(() => {
    const expPath = statusQuery.data?.dataset.expected_path;
    const isCloud = Boolean(statusQuery.data?.render_memory_limited);
    if (expPath && !datasetPathInput && !(isCloud && /^[A-Za-z]:[\\/]/.test(expPath))) {
      setDatasetPathInput(expPath);
    }
  }, [statusQuery.data?.dataset.expected_path, statusQuery.data?.render_memory_limited, datasetPathInput]);

  useEffect(() => {
    if (!statusQuery.data?.dataset.available) {
      setBackendSamples([]);
      return;
    }
    let cancelled = false;
    api
      .getVisionSampleImages(4)
      .then((res) => {
        if (!cancelled) setBackendSamples(res.samples);
      })
      .catch(() => {
        if (!cancelled) setBackendSamples([]);
      });
    return () => {
      cancelled = true;
    };
  }, [statusQuery.data?.dataset.available, statusQuery.data?.dataset.expected_path]);

  useEffect(() => {
    if (trainQuery.data?.status !== 'running') return;
    const timer = window.setInterval(() => {
      trainQuery.reload();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [trainQuery.data?.status, trainQuery.reload]);

  useEffect(() => {
    if (trainQuery.data?.status === 'completed') {
      statusQuery.reload();
      evalQuery.reload();
      expQuery.reload();
    }
  }, [trainQuery.data?.status]);

  useEffect(() => {
    const list = expQuery.data?.experiments ?? [];
    if (list.length >= 2 && !expA && !expB) {
      setExpA(list[1]?.experiment_id ?? '');
      setExpB(list[0]?.experiment_id ?? '');
    }
  }, [expQuery.data?.experiments, expA, expB]);

  const handleSetDatasetPath = async (e: React.FormEvent) => {
    e.preventDefault();
    setDatasetActionErr(null);
    setDatasetNotice(null);
    const trimmed = datasetPathInput.trim();
    if (statusQuery.data?.render_memory_limited && /^[A-Za-z]:[\\/]/.test(trimmed)) {
      setDatasetActionErr(
        `Windows local path '${trimmed}' cannot be accessed by the remote Render cloud server. Do not send Windows paths to Render—run DiaPredict locally on Windows to validate and train on local APTOS folders.`,
      );
      return;
    }
    setDatasetBusy(true);
    try {
      const res = await api.setVisionDatasetPath(trimmed);
      setBrowserScan(null);
      setDatasetNotice(
        res.dataset.validation_passed
          ? {
              kind: 'success',
              text: `Backend dataset validated (${res.dataset.valid_images ?? 0} valid training images, ${res.dataset.n_test_images ?? 0} test images).`,
            }
          : {
              kind: 'warning',
              text: 'Backend path updated, but dataset validation reported missing or invalid items below.',
            },
      );
      statusQuery.reload();
    } catch (err) {
      setDatasetActionErr(err instanceof Error ? err.message : 'Failed to set dataset folder');
    } finally {
      setDatasetBusy(false);
    }
  };

  const handleBrowseFolder = async () => {
    setDatasetActionErr(null);
    setDatasetNotice(null);
    setDatasetBusy(true);
    try {
      const res = await api.browseVisionFolder();
      if (!res.cancelled && res.dataset) {
        setBrowserScan(null);
        setDatasetPathInput(res.dataset.expected_path);
        setDatasetNotice(
          res.dataset.validation_passed
            ? {
                kind: 'success',
                text: `Selected & backend validated (${res.dataset.valid_images ?? 0} valid training images, ${res.dataset.n_test_images ?? 0} test images).`,
              }
            : {
                kind: 'warning',
                text: 'Folder selected, but backend validation reported missing or invalid items below.',
              },
        );
        statusQuery.reload();
      }
    } catch (err) {
      setDatasetActionErr(err instanceof Error ? err.message : 'Browse failed');
    } finally {
      setDatasetBusy(false);
    }
  };

  const handleSelectDatasetFolder = async () => {
    setDatasetActionErr(null);
    setDatasetNotice(null);

    const picker = (window as Window & {
      showDirectoryPicker?: (opts?: { mode?: 'read' | 'readwrite' }) => Promise<FileSystemDirectoryHandle>;
    }).showDirectoryPicker;

    if (typeof picker !== 'function') {
      setDatasetActionErr(
        'Browser directory picker (showDirectoryPicker) is not supported in this browser. Use "Browse Dataset Folder" or enter D:\\Datasets\\aptos2019 manually.',
      );
      return;
    }

    setDatasetBusy(true);
    try {
      const dirHandle = await picker({ mode: 'read' });

      const countImagesInSubdir = async (name: string): Promise<{ present: boolean; count: number; sampleFiles: File[] }> => {
        try {
          const sub = await dirHandle.getDirectoryHandle(name);
          let count = 0;
          const sampleFiles: File[] = [];
          const iter = (sub as unknown as { values: () => AsyncIterable<FileSystemHandle> }).values();
          for await (const entry of iter) {
            if (entry.kind === 'file' && /\.(png|jpg|jpeg)$/i.test(entry.name)) {
              count += 1;
              if (sampleFiles.length < 4) {
                sampleFiles.push(await (entry as FileSystemFileHandle).getFile());
              }
            }
          }
          return { present: true, count, sampleFiles };
        } catch {
          return { present: false, count: 0, sampleFiles: [] };
        }
      };

      const readCsvText = async (name: string): Promise<{ present: boolean; text: string; rowCount: number }> => {
        try {
          const fh = await dirHandle.getFileHandle(name);
          const file = await fh.getFile();
          const text = await file.text();
          const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
          return { present: true, text, rowCount: Math.max(0, lines.length - 1) };
        } catch {
          return { present: false, text: '', rowCount: 0 };
        }
      };

      const [trainImgs, testImgs, trainCsv, testCsv, sampleSubCsv] = await Promise.all([
        countImagesInSubdir('train_images'),
        countImagesInSubdir('test_images'),
        readCsvText('train.csv'),
        readCsvText('test.csv'),
        readCsvText('sample_submission.csv'),
      ]);

      const classCounts: Record<string, number> = {};
      const labelById = new Map<string, number>();
      if (trainCsv.present && trainCsv.text) {
        const lines = trainCsv.text.split(/\r?\n/).filter((l) => l.trim().length > 0);
        const header = lines[0]?.split(',').map((h) => h.trim()) ?? [];
        const idIdx = header.indexOf('id_code');
        const diagIdx = header.indexOf('diagnosis');
        if (idIdx >= 0 && diagIdx >= 0) {
          for (let i = 1; i < lines.length; i += 1) {
            const cols = lines[i].split(',');
            const idCode = cols[idIdx]?.trim();
            const diagStr = cols[diagIdx]?.trim();
            const label = DR_LABEL_MAP[diagStr];
            if (label) {
              classCounts[label] = (classCounts[label] ?? 0) + 1;
              if (idCode && labelById.size < 200) labelById.set(idCode, Number(diagStr));
            }
          }
        }
      }

      const samples: VisionSampleImage[] = trainImgs.sampleFiles.map((f) => {
        const stem = f.name.replace(/\.[^.]+$/, '');
        const diag = labelById.get(stem) ?? null;
        return {
          id_code: stem,
          filename: f.name,
          diagnosis: diag,
          diagnosis_label: diag !== null ? (DR_LABEL_MAP[String(diag)] ?? 'Unknown') : 'Unlabeled',
          data_url: URL.createObjectURL(f),
        };
      });

      const requiredItems = [
        { name: 'train_images/', present: trainImgs.present, count: trainImgs.count, kind: 'images' },
        { name: 'test_images/', present: testImgs.present, count: testImgs.count, kind: 'images' },
        { name: 'train.csv', present: trainCsv.present, count: trainCsv.rowCount, kind: 'rows' },
        { name: 'test.csv', present: testCsv.present, count: testCsv.rowCount, kind: 'rows' },
        { name: 'sample_submission.csv', present: sampleSubCsv.present, count: sampleSubCsv.rowCount, kind: 'rows' },
      ];

      const foundCount = requiredItems.filter((item) => item.present).length;
      const isCloud = Boolean(statusQuery.data?.render_memory_limited);
      const resolved = isCloud
        ? { matched: false, resolved_path: null as string | null, dataset: undefined }
        : await api.resolveLocalVisionFolder(dirHandle.name, datasetPathInput);
      setBrowserScan({
        folderName: dirHandle.name,
        requiredItems,
        classCounts,
        samples,
        backendMatched: resolved.matched,
      });

      if (resolved.matched && resolved.resolved_path) {
        setDatasetPathInput(resolved.resolved_path);
        setDatasetNotice({
          kind: resolved.dataset?.validation_passed ? 'success' : 'warning',
          text: resolved.dataset?.validation_passed
            ? `Selected '${dirHandle.name}' and backend validated ${resolved.resolved_path} (without uploading dataset).`
            : `Connected backend to ${resolved.resolved_path}, but backend validation reported missing or invalid items.`,
        });
        statusQuery.reload();
      } else if (isCloud) {
        setDatasetNotice({
          kind: 'info',
          text: `Browser folder inspected ('${dirHandle.name}': ${foundCount}/5 required items found locally). Browser folder selection cannot expose a Windows directory to the remote Render backend—run DiaPredict locally on Windows to validate and train.`,
        });
      } else {
        setDatasetNotice({
          kind: 'info',
          text: `Browser folder inspected ('${dirHandle.name}': ${foundCount}/5 required items found). Browser security hides the full OS path—enter the local path (e.g. D:\\Datasets\\aptos2019) and click "Validate & Set Folder", or use "Browse Dataset Folder".`,
        });
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        // User cancelled directory picker
      } else {
        setDatasetActionErr(err instanceof Error ? err.message : 'Failed to inspect selected folder');
      }
    } finally {
      setDatasetBusy(false);
    }
  };

  const handleRunIntegrityReport = async () => {
    setIntegrityBusy(true);
    setDatasetActionErr(null);
    try {
      const rep = await api.getVisionIntegrityReport();
      setIntegrityReport(rep);
    } catch (err) {
      setDatasetActionErr(err instanceof Error ? err.message : 'Integrity check failed');
    } finally {
      setIntegrityBusy(false);
    }
  };

  const handleStartTraining = async () => {
    setTrainActionErr(null);
    try {
      await api.startVisionTraining({
        epochs: trainEpochs,
        batch_size: trainBatchSize,
        lr: trainLr,
        seed: trainSeed,
        cpu_lite: trainMode === 'cpu_lite',
        smoke_test: trainMode === 'smoke',
      });
      trainQuery.reload();
    } catch (err) {
      setTrainActionErr(err instanceof Error ? err.message : 'Failed to start training');
    }
  };

  const handleCompareExperiments = async () => {
    if (!expA || !expB || expA === expB) {
      setCompareErr('Select two different experiments to compare.');
      return;
    }
    setCompareErr(null);
    try {
      const res = await api.compareVisionExperiments(expA, expB);
      setCompareRes(res);
    } catch (err) {
      setCompareErr(err instanceof Error ? err.message : 'Comparison failed');
    }
  };

  useEffect(() => {
    return () => {
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    };
  }, [localPreviewUrl]);

  const handleFileChange = (file: File | null) => {
    setPredictError(null);
    setClientFileError(null);
    if (localPreviewUrl) {
      URL.revokeObjectURL(localPreviewUrl);
      setLocalPreviewUrl(null);
    }
    if (!file) {
      setSelectedFile(null);
      return;
    }
    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    if (!['jpg', 'jpeg', 'png'].includes(ext)) {
      setSelectedFile(null);
      setClientFileError(`Unsupported file extension '.${ext}'. Please upload a JPG, JPEG, or PNG retinal image.`);
      return;
    }
    if (file.size === 0) {
      setSelectedFile(null);
      setClientFileError('Selected file is empty (0 bytes).');
      return;
    }
    setSelectedFile(file);
    setLocalPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyzeImage = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    setPredicting(true);
    setPredictError(null);
    try {
      const [pRes, rRes] = await Promise.all([
        api.predictVisionImage(selectedFile),
        api.runVisionRobustness(selectedFile),
      ]);
      setPredictRes(pRes);
      setRobRes(rRes);
    } catch (err) {
      setPredictError(err instanceof Error ? err.message : 'Image analysis failed');
    } finally {
      setPredicting(false);
    }
  };

  if (statusQuery.loading && !statusQuery.data) return <LoadingState />;
  if (statusQuery.error || !statusQuery.data) {
    return <ErrorState message={statusQuery.error || 'Failed to load Vision Lab'} onRetry={statusQuery.reload} />;
  }

  const st = statusQuery.data;
  const activePredict = demoMode ? SYNTHETIC_PREDICT_RESPONSE : predictRes;
  const activeEval = demoMode ? SYNTHETIC_EVAL_RESPONSE : evalQuery.data;
  const activeRob = demoMode ? SYNTHETIC_ROBUSTNESS_RESPONSE : robRes;
  const activeTrain = demoMode ? SYNTHETIC_TRAINING_STATUS : trainQuery.data;

  const visionState = demoMode
    ? 'Synthetic Demo Mode'
    : trainQuery.data?.status === 'running'
    ? 'Training'
    : st.render_memory_limited && !st.inference_ready
    ? 'Inference Unavailable (512 MB Limit)'
    : st.inference_ready && st.training_mode === 'smoke_test'
    ? 'Smoke Test Completed'
    : st.inference_ready && st.dataset.validation_passed
    ? 'Trained'
    : st.checkpoint_exists && !st.dataset.validation_passed
    ? 'Checkpoint Loaded · Dataset Unavailable'
    : st.dataset.validation_passed
    ? 'Dataset Validated · Pending Training'
    : st.render_memory_limited
    ? 'Dataset Not Configured (Cloud Mode)'
    : 'Dataset Not Found';

  const stateBadgeClass = demoMode
    ? 'border-indigo-300 bg-indigo-50 text-indigo-900'
    : visionState === 'Trained'
    ? 'border-teal-300 bg-teal-50 text-teal-900'
    : visionState === 'Training'
    ? 'border-blue-300 bg-blue-50 text-blue-900'
    : 'border-amber-300 bg-amber-50 text-amber-900';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            DiaPredict Vision Lab – Explainable Retinal Image Analysis
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Independent computer vision research module for 5-class diabetic retinopathy (DR) severity grading
            using EfficientNet-B0 and Grad-CAM (separate from the Pima tabular diabetes model).
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setDemoMode((v) => !v)}
            className={`rounded-md border px-3 py-1 text-xs font-semibold transition ${
              demoMode
                ? 'border-indigo-600 bg-indigo-600 text-white hover:bg-indigo-700'
                : 'border-slate-300 bg-white text-slate-800 hover:bg-slate-50'
            }`}
          >
            {demoMode ? 'Synthetic Demo Mode: ON' : 'Enable Synthetic Demo Mode'}
          </button>
          <span className={`rounded-md border px-3 py-1 font-mono text-xs font-semibold ${stateBadgeClass}`}>
            {visionState.toUpperCase()}
          </span>
        </div>
      </div>

      {demoMode && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-200 bg-indigo-50/80 px-4 py-3 text-xs text-indigo-950">
          <div>
            <strong>Synthetic Demo Mode Active:</strong> {SYNTHETIC_DEMO_DISCLAIMER}{' '}
            <span className="text-indigo-800">
              (The real APTOS 2019 dataset is not configured on the cloud backend; backend validation remains{' '}
              <code>{String(Boolean(st.dataset.validation_passed))}</code>.)
            </span>
          </div>
          <button
            type="button"
            onClick={() => setDemoMode(false)}
            className="rounded border border-indigo-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-indigo-900 hover:bg-indigo-100"
          >
            Exit Demo Mode
          </button>
        </div>
      )}

      <div className="flex flex-wrap gap-2 border-b border-slate-200">
        {[
          { id: 'overview' as const, label: 'Overview & Dataset' },
          { id: 'predict' as const, label: 'Retinal Analysis & Grad-CAM' },
          { id: 'evaluation' as const, label: 'Evaluation Dashboard' },
          { id: 'robustness' as const, label: 'Quality & Robustness' },
          { id: 'experiments' as const, label: 'Vision Experiments' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`border-b-2 px-4 py-2 text-xs font-semibold transition-colors ${
              tab === t.id
                ? 'border-slate-900 text-slate-900'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'overview' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="APTOS 2019 Dataset"
              value={
                demoMode
                  ? '3,662 Train · 1,928 Test'
                  : st.dataset.validation_passed
                  ? 'Validated'
                  : st.dataset.available
                  ? 'Validation Failed'
                  : st.render_memory_limited
                  ? 'Dataset Not Configured'
                  : 'Not Found'
              }
              sublabel={
                demoMode
                  ? 'Illustrative demo counts (real backend unvalidated)'
                  : st.dataset.available
                  ? `${st.dataset.n_rows.toLocaleString()} train · ${(st.dataset.n_test_rows ?? 0).toLocaleString()} test`
                  : st.render_memory_limited
                  ? 'Cloud mode: configure APTOS_DATASET_DIR or run locally'
                  : 'Configure local folder (e.g. D:\\Datasets\\aptos2019)'
              }
              accent={demoMode ? 'navy' : st.dataset.validation_passed ? 'teal' : 'red'}
            />
            <MetricCard
              label="EfficientNet-B0 Checkpoint"
              value={
                st.checkpoint_exists
                  ? st.inference_ready
                    ? st.training_mode === 'smoke_test'
                      ? 'Smoke Test'
                      : 'Loaded'
                    : 'Artifact Only'
                  : 'Pending'
              }
              sublabel={
                st.render_memory_limited
                  ? 'Inference disabled on 512 MB Free Tier'
                  : st.training_mode === 'cpu_lite'
                  ? 'CPU-Lite checkpoint (models/vision/)'
                  : 'models/vision/efficientnet_b0_aptos.pt'
              }
              accent={st.checkpoint_exists && st.inference_ready ? 'teal' : 'slate'}
            />
            <MetricCard
              label="PyTorch Runtime"
              value={st.environment.torch}
              sublabel={st.environment.cuda_available ? 'CUDA GPU' : 'CPU mode'}
              accent="navy"
            />
            <MetricCard
              label="torchvision"
              value={st.environment.torchvision_installed ? 'Installed' : 'Missing'}
              sublabel="Required for EfficientNet-B0 training"
              accent={st.environment.torchvision_installed ? 'teal' : 'red'}
            />
          </div>

          {!st.environment.torchvision_installed && (
            <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <div className="font-semibold">torchvision Dependency Missing</div>
                <p className="mt-1">
                  PyTorch (<code className="rounded bg-amber-100 px-1">{st.environment.torch}</code>) is installed,
                  but <code className="rounded bg-amber-100 px-1">torchvision</code> is required to build and train
                  EfficientNet-B0. Install it with <code className="rounded bg-amber-100 px-1">pip install torchvision</code>.
                </p>
              </div>
            </div>
          )}

          {(() => {
            const activeClassCounts = demoMode
              ? SYNTHETIC_CLASS_COUNTS
              : st.dataset.class_counts && Object.keys(st.dataset.class_counts).length > 0
              ? st.dataset.class_counts
              : browserScan?.classCounts ?? {};
            if (Object.keys(activeClassCounts).length === 0) return null;
            return (
              <SectionCard
                title={
                  demoMode
                    ? 'APTOS 2019 Class Distribution (Synthetic Demo Data)'
                    : 'APTOS 2019 Class Distribution (DR Severity 0–4)'
                }
                subtitle={
                  demoMode
                    ? 'Illustrative 5-class distribution (3,662 train · 1,928 test) – not live backend data'
                    : 'Class imbalance across diabetic retinopathy severity grades from train.csv'
                }
              >
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart
                    data={Object.entries(activeClassCounts).map(([name, count]) => ({ name, count }))}
                    margin={{ top: 8, right: 16, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" name="Images" fill="#0f766e" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </SectionCard>
            );
          })()}

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <SectionCard title="Scope Separation: Tabular vs. Vision" subtitle="Two independent research tasks">
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700">
                <li>
                  <strong>Tabular Pipeline (Pima Indians):</strong> Estimates diabetes risk score from 8 numeric
                  clinical measurements.
                </li>
                <li>
                  <strong>Vision Lab (APTOS 2019):</strong> Grades diabetic retinopathy severity (0: No DR to 4:
                  Proliferative DR) from retinal fundus photographs.
                </li>
                <li>
                  <strong>Clinical Boundary:</strong> Retinal fundus images do <strong>not</strong> diagnose diabetes,
                  and the two pipelines never share weights or predictions.
                </li>
              </ul>
            </SectionCard>

            <SectionCard title="APTOS 2019 Governance &amp; Usage Terms" subtitle={st.governance.source}>
              <p className="text-xs leading-relaxed text-slate-700">{st.governance.terms_and_restrictions}</p>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                <strong>Population &amp; Camera Limitations:</strong> {st.governance.population_limitations}
              </p>
            </SectionCard>
          </div>

          <SectionCard
            title="APTOS 2019 Dataset Folder &amp; Validation"
            subtitle="Select your local aptos2019 folder (e.g. D:\Datasets\aptos2019) without uploading the 5.5 GB dataset. Training stays blocked until validation passes."
          >
            {!st.dataset.validation_passed && (
              <div className="mb-3 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
                <div className="font-semibold text-slate-900">
                  {st.render_memory_limited ? 'Cloud Mode: Dataset Not Configured' : 'Local Mode: Select & Validate APTOS 2019'}
                </div>
                {st.render_memory_limited ? (
                  <div className="mt-1 space-y-1 leading-relaxed text-[11px] text-slate-600">
                    <p>
                      A Windows local path (such as <code className="rounded bg-slate-200/70 px-1">D:\Datasets\aptos2019</code>) cannot
                      be accessed by the deployed Render Linux server. Training is blocked until a valid dataset is available.
                    </p>
                    <p>
                      <strong>Cloud option:</strong> Set <code className="rounded bg-slate-200/70 px-1">APTOS_DATASET_DIR</code> on a
                      persistent cloud volume containing the 5 APTOS files (note: Render Free Tier has no persistent disk and 512 MB RAM).
                      <strong> Local Windows option:</strong> Run{' '}
                      <code className="rounded bg-slate-200/70 px-1">uvicorn backend.main:app --host 127.0.0.1 --port 8000</code> and{' '}
                      <code className="rounded bg-slate-200/70 px-1">npm run dev</code> locally, then select your local{' '}
                      <code className="rounded bg-slate-200/70 px-1">aptos2019</code> folder.
                    </p>
                  </div>
                ) : (
                  <ol className="mt-1.5 list-decimal space-y-0.5 pl-4 text-[11px] text-slate-600">
                    <li>
                      Place <code className="rounded bg-slate-200/70 px-1">train.csv</code>,{' '}
                      <code className="rounded bg-slate-200/70 px-1">test.csv</code>,{' '}
                      <code className="rounded bg-slate-200/70 px-1">sample_submission.csv</code>,{' '}
                      <code className="rounded bg-slate-200/70 px-1">train_images/</code>, and{' '}
                      <code className="rounded bg-slate-200/70 px-1">test_images/</code> inside your local folder.
                    </li>
                    <li>
                      Click <strong>Select Dataset Folder</strong>, <strong>Browse Dataset Folder</strong>, or enter the path and click{' '}
                      <strong>Validate &amp; Set Folder</strong>.
                    </li>
                  </ol>
                )}
              </div>
            )}
            <form onSubmit={handleSetDatasetPath} className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleSelectDatasetFolder}
                disabled={datasetBusy}
                className="inline-flex items-center gap-1.5 rounded-md bg-teal-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
              >
                {datasetBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FolderSearch className="h-3.5 w-3.5" />}
                Select Dataset Folder
              </button>
              <input
                type="text"
                value={datasetPathInput}
                onChange={(e) => setDatasetPathInput(e.target.value)}
                placeholder="D:\Datasets\aptos2019 (containing train.csv, test.csv, train_images/, test_images/)"
                className="min-w-[260px] flex-1 rounded-md border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900"
              />
              {!st.render_memory_limited && (
                <button
                  type="button"
                  onClick={handleBrowseFolder}
                  disabled={datasetBusy}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                  Browse Dataset Folder
                </button>
              )}
              <button
                type="submit"
                disabled={datasetBusy}
                className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                Validate &amp; Set Folder
              </button>
            </form>

            {datasetNotice && (
              <div
                className={`mt-2.5 flex items-start gap-2 rounded-md border px-3 py-2 text-xs font-medium ${
                  datasetNotice.kind === 'success'
                    ? 'border-teal-200 bg-teal-50/70 text-teal-900'
                    : datasetNotice.kind === 'warning'
                    ? 'border-amber-200 bg-amber-50/70 text-amber-900'
                    : 'border-blue-200 bg-blue-50/70 text-blue-900'
                }`}
              >
                {datasetNotice.kind === 'success' ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
                ) : (
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                )}
                <span>{datasetNotice.text}</span>
              </div>
            )}
            {datasetActionErr && (
              <div className="mt-2.5 flex items-center gap-2 rounded-md border border-rose-200 bg-rose-50/70 px-3 py-2 text-xs font-medium text-rose-800">
                <XCircle className="h-4 w-4 shrink-0 text-rose-700" />
                <span>{datasetActionErr}</span>
              </div>
            )}

            {(() => {
              const items = demoMode
                ? SYNTHETIC_REQUIRED_ITEMS
                : browserScan?.requiredItems ?? st.dataset.required_items ?? [];
              const foundCount = items.filter((item) => item.present).length;
              const backendConfigured = Boolean(st.dataset.available && !st.render_memory_limited);
              return (
                <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Browser Folder Inspected</div>
                    <div className="mt-0.5 font-mono font-semibold text-slate-900">
                      {browserScan ? `Yes (${browserScan.folderName})` : 'Not inspected'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Required Files Found</div>
                    <div className="mt-0.5 font-mono font-semibold text-slate-900">
                      {items.length > 0 ? `${foundCount}/5` : '0/5'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Backend Path Configured</div>
                    <div className="mt-0.5 truncate font-mono font-semibold text-slate-900">
                      {st.render_memory_limited
                        ? 'Blocked (Cloud Mode)'
                        : backendConfigured
                        ? st.dataset.expected_path
                        : 'Not configured'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Backend Validation Passed</div>
                    <div
                      className={`mt-0.5 font-mono font-semibold ${
                        st.dataset.validation_passed ? 'text-teal-800' : 'text-rose-800'
                      }`}
                    >
                      {st.dataset.validation_passed ? 'Passed' : 'Blocked / Not Validated'}
                    </div>
                  </div>
                </div>
              );
            })()}

            {(() => {
              const items = browserScan?.requiredItems ?? st.dataset.required_items ?? [];
              if (items.length === 0) return null;
              return (
                <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
                  {items.map((item) => (
                    <div
                      key={item.name}
                      className={`rounded-lg border p-2.5 text-xs ${
                        item.present ? 'border-teal-200 bg-teal-50/50' : 'border-rose-200 bg-rose-50/50'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono font-semibold text-slate-900">{item.name}</span>
                        {item.present ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-teal-700" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5 text-rose-700" />
                        )}
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-slate-600">
                        {item.present ? `${item.count.toLocaleString()} ${item.kind}` : 'Missing'}
                      </div>
                    </div>
                  ))}
                </div>
              );
            })()}

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="text-slate-500">Valid Images</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-slate-900">{st.dataset.valid_images ?? 0}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="text-slate-500">Missing Images</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-rose-800">{st.dataset.missing_images ?? 0}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="text-slate-500">Corrupt/Unreadable</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-rose-800">{st.dataset.corrupt_images ?? 0}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="text-slate-500">Duplicate Files</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-amber-800">{st.dataset.duplicate_files ?? 0}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="text-slate-500">Invalid Labels</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-rose-800">{st.dataset.invalid_labels ?? 0}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="text-slate-500">Duplicate CSV IDs</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-amber-800">{st.dataset.duplicate_entries ?? 0}</div>
              </div>
            </div>

            {!st.dataset.validation_passed && !demoMode && (
              <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50/70 p-3 text-xs text-rose-900">
                <div className="font-semibold">Validation Issues (Training Blocked)</div>
                <ul className="mt-1 list-disc space-y-0.5 pl-4 font-mono text-[11px]">
                  {(st.dataset.missing_files ?? []).map((msg, i) => (
                    <li key={`m-${i}`}>{msg}</li>
                  ))}
                  {(st.dataset.validation_errors ?? []).map((msg, i) => (
                    <li key={`v-${i}`}>{msg}</li>
                  ))}
                </ul>
              </div>
            )}

            {(() => {
              const previewSamples = demoMode
                ? SYNTHETIC_SAMPLES
                : backendSamples.length > 0
                ? backendSamples
                : browserScan?.samples ?? [];
              if (previewSamples.length === 0) return null;
              return (
                <div className="mt-4">
                  <div className="mb-2 text-xs font-semibold text-slate-800">
                    Sample Retinal Image Previews ({previewSamples.length})
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    {previewSamples.map((s) => (
                      <div key={s.id_code} className="rounded-lg border border-slate-200 bg-slate-50 p-2 text-center">
                        <img
                          src={s.data_url}
                          alt={s.filename}
                          className="mx-auto h-28 w-28 rounded border border-slate-200 object-cover bg-slate-900"
                        />
                        <div className="mt-1.5 truncate font-mono text-[11px] font-medium text-slate-800">{s.filename}</div>
                        <div className="text-[11px] text-teal-800">
                          {s.diagnosis !== null ? `${s.diagnosis} – ${s.diagnosis_label}` : s.diagnosis_label}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })()}

            <div className="mt-4 border-t border-slate-200 pt-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800">
                  Dataset Integrity &amp; Preprocessing Validation
                </span>
                <button
                  type="button"
                  onClick={handleRunIntegrityReport}
                  disabled={integrityBusy || !st.dataset.validation_passed}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-40"
                >
                  {integrityBusy && <Loader2 className="h-3 w-3 animate-spin" />}
                  Verify Splits &amp; Tensor Preprocessing
                </button>
              </div>
              {integrityReport && (
                <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-3 text-xs">
                  <div className="rounded border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Train / Test Filename Overlap</div>
                    <div className="mt-0.5 font-mono font-semibold text-teal-800">
                      {integrityReport.dataset.train_test_filename_overlap ?? 0} overlapping files
                    </div>
                  </div>
                  <div className="rounded border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Stratified 70/15/15 Split Preview</div>
                    <div className="mt-0.5 font-mono font-semibold text-slate-900">
                      {integrityReport.split_preview
                        ? `${integrityReport.split_preview.train} / ${integrityReport.split_preview.val} / ${integrityReport.split_preview.test} (seed ${integrityReport.split_preview.seed})`
                        : 'Insufficient rows'}
                    </div>
                  </div>
                  <div className="rounded border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-slate-500">Preprocessing Tensor Check</div>
                    <div className="mt-0.5 font-mono font-semibold text-slate-900">
                      {integrityReport.preprocessing_check
                        ? `${integrityReport.preprocessing_check.samples_finite_ok}/${integrityReport.preprocessing_check.samples_checked} OK · [${integrityReport.preprocessing_check.tensor_shape?.join(', ')}]`
                        : 'N/A'}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </SectionCard>

          <SectionCard
            title="Training Progress &amp; Epoch Metrics"
            subtitle="Explicitly user-triggered EfficientNet-B0 training (never auto-started). Configure mode, epochs, batch size, learning rate, and seed."
            action={
              <div className="flex items-center gap-2">
                <button
                  onClick={handleStartTraining}
                  disabled={!st.dataset.validation_passed || !st.environment.torchvision_installed || trainQuery.data?.status === 'running'}
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
                >
                  <PlayCircle className="h-3.5 w-3.5" />
                  {trainMode === 'smoke' ? 'Run Smoke Test' : trainMode === 'cpu_lite' ? 'Start Training (CPU-Lite)' : 'Start Full Training'}
                </button>
                <button
                  onClick={trainQuery.reload}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <RefreshCw className="h-3 w-3" />
                  Refresh Status
                </button>
              </div>
            }
          >
            <div className="mb-4 grid grid-cols-2 gap-3 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs sm:grid-cols-5">
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Workflow Mode</label>
                <select
                  value={trainMode}
                  onChange={(e) => {
                    const m = e.target.value as 'smoke' | 'cpu_lite' | 'full';
                    setTrainMode(m);
                    if (m === 'smoke') {
                      setTrainEpochs(2);
                      setTrainBatchSize(8);
                    } else if (m === 'cpu_lite') {
                      setTrainEpochs(5);
                      setTrainBatchSize(16);
                    } else {
                      setTrainEpochs(8);
                      setTrainBatchSize(16);
                    }
                  }}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                >
                  <option value="smoke">Smoke Test (60 train, fast CPU)</option>
                  <option value="cpu_lite">CPU-Lite (400 train)</option>
                  <option value="full">Full Dataset (all rows)</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={trainEpochs}
                  onChange={(e) => setTrainEpochs(Math.max(1, Number(e.target.value) || 1))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Batch Size</label>
                <input
                  type="number"
                  min={2}
                  max={128}
                  value={trainBatchSize}
                  onChange={(e) => setTrainBatchSize(Math.max(2, Number(e.target.value) || 8))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Learning Rate</label>
                <input
                  type="number"
                  step="0.0001"
                  min={0.00001}
                  max={0.1}
                  value={trainLr}
                  onChange={(e) => setTrainLr(Number(e.target.value) || 0.0003)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Random Seed</label>
                <input
                  type="number"
                  min={0}
                  value={trainSeed}
                  onChange={(e) => setTrainSeed(Math.max(0, Number(e.target.value) || 42))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                />
              </div>
            </div>
            {trainActionErr && <p className="mb-2 text-xs text-rose-700">{trainActionErr}</p>}
            {activeTrain && activeTrain.status !== 'idle' && (demoMode || !activeTrain.stale_without_dataset) ? (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-slate-900 uppercase">
                    {demoMode ? 'SYNTHETIC DEMO · ' : ''}Status: {activeTrain.status} · Epoch{' '}
                    {activeTrain.current_epoch}/{activeTrain.total_epochs}
                  </span>
                  {activeTrain.best_val_qwk !== undefined && (
                    <span className="font-mono text-slate-600">
                      Best Val QWK: {activeTrain.best_val_qwk} (Epoch {activeTrain.best_epoch})
                    </span>
                  )}
                </div>
                {activeTrain.total_epochs > 0 && (
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                    <div
                      className="h-full bg-slate-900 transition-all"
                      style={{ width: `${Math.min(100, Math.round((activeTrain.current_epoch / activeTrain.total_epochs) * 100))}%` }}
                    />
                  </div>
                )}
                {activeTrain.history.length > 0 && (
                  <ResponsiveContainer width="100%" height={240}>
                    <LineChart data={activeTrain.history} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend verticalAlign="top" height={28} />
                      <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#1e3a5f" strokeWidth={2} />
                      <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#be123c" strokeWidth={2} />
                      <Line type="monotone" dataKey="val_accuracy" name="Val Accuracy" stroke="#0284c7" strokeWidth={2} />
                      <Line type="monotone" dataKey="val_qwk" name="Val QWK" stroke="#0f766e" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-600">
                {trainQuery.data?.stale_without_dataset
                  ? 'Training is blocked because the APTOS 2019 dataset is not configured on this host (a pre-computed artifact exists in models/vision/ but is not proof of training on an active dataset).'
                  : 'No training run in progress (status: idle). Validate the APTOS 2019 dataset first, then choose Smoke Test, CPU-Lite, or Full Training.'}
              </p>
            )}
          </SectionCard>

          <SectionCard title="Setup &amp; Standalone Training Instructions" subtitle="Separate from FastAPI startup">
            <pre className="overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100">
{`# 1. Accept APTOS 2019 terms on Kaggle and place files at:
#    data/aptos2019/train.csv
#    data/aptos2019/train_images/*.png
# 2. Ensure torchvision is installed:
pip install torchvision
# 3. Run standalone training (supports --cpu-lite for CPU-only machines):
python -m src.vision.train --cpu-lite --epochs 5`}
            </pre>
          </SectionCard>
        </div>
      )}

      {tab === 'predict' && (
        <div className="space-y-6">
          <SectionCard
            title="Upload Retinal Fundus Image (JPG, JPEG, PNG)"
            subtitle="Images are processed in memory for technical quality checks and (when trained) EfficientNet-B0 + Grad-CAM; not stored on disk."
          >
            <form onSubmit={handleAnalyzeImage} className="flex flex-wrap items-center gap-4">
              <input
                type="file"
                accept=".jpg,.jpeg,.png"
                onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
                className="text-xs text-slate-700"
              />
              <button
                type="submit"
                disabled={!selectedFile || predicting || (Boolean(st.render_memory_limited) && !st.inference_ready)}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
              >
                <Upload className="h-3.5 w-3.5" />
                {predicting ? 'Analyzing Image...' : 'Analyze Retinal Image'}
              </button>
            </form>
            {st.render_memory_limited && !st.inference_ready && !demoMode && (
              <div className="mt-3 flex items-start gap-2 rounded border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>
                  {st.inference_unavailable_reason ||
                    'PyTorch + EfficientNet-B0 inference and Grad-CAM are unavailable on Render Free Tier (512 MB RAM). Run locally for live retinal image inference.'}
                </span>
              </div>
            )}
            {clientFileError && (
              <div className="mt-3 rounded border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                {clientFileError}
              </div>
            )}
            {localPreviewUrl && selectedFile && (
              <div className="mt-4 flex items-center gap-4 rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                <img src={localPreviewUrl} alt="Selected retinal preview" className="h-20 w-20 rounded border border-slate-200 object-cover" />
                <div className="text-xs text-slate-700">
                  <div className="font-semibold text-slate-900">{selectedFile.name}</div>
                  <div className="font-mono text-[11px] text-slate-500">
                    {(selectedFile.size / 1024).toFixed(1)} KB · Ready for quality inspection &amp; inference
                  </div>
                </div>
              </div>
            )}
            {predictError && (
              <div className="mt-3 rounded border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                {predictError}
              </div>
            )}
            <p className="mt-3 text-[11px] text-slate-500">
              Retinal image analysis estimates diabetic retinopathy severity only and does not diagnose diabetes.
            </p>
          </SectionCard>

          {activePredict && (
            <div className="space-y-6">
              {demoMode && (
                <div className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-medium text-indigo-900">
                  Illustrative – not actual model inference. Showing deterministic synthetic retinal fundus &amp; Grad-CAM demonstration.
                </div>
              )}
              {activePredict.status === 'pending_model' && (
                <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <div className="font-semibold">Model Inference &amp; Grad-CAM Pending Training</div>
                    <p className="mt-1">{activePredict.message}</p>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
                <MetricCard
                  label="Resolution"
                  value={`${activePredict.quality.width} × ${activePredict.quality.height}`}
                  sublabel={activePredict.quality.resolution_ok ? 'Meets 224×224 min' : 'Below 224px'}
                  accent={activePredict.quality.resolution_ok ? 'teal' : 'red'}
                />
                <MetricCard
                  label="Sharpness (Laplacian Var)"
                  value={activePredict.quality.blur_laplacian_var}
                  sublabel="Higher = sharper edges"
                  accent="navy"
                />
                <MetricCard
                  label="Brightness (Mean)"
                  value={`${activePredict.quality.brightness_mean} / 255`}
                  accent="slate"
                />
                <MetricCard
                  label="Contrast (RMS Std)"
                  value={activePredict.quality.contrast_std}
                  accent="slate"
                />
              </div>

              {activePredict.quality.technical_warnings.length > 0 && (
                <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                  <div className="font-semibold">Technical Quality Warnings</div>
                  <ul className="mt-1 list-disc pl-4">
                    {activePredict.quality.technical_warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              {activePredict.status === 'ready' && activePredict.probabilities && activePredict.gradcam && (
                <div className="space-y-6">
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                    <MetricCard
                      label="Predicted DR Severity"
                      value={`${activePredict.predicted_class} – ${activePredict.predicted_label}`}
                      sublabel={demoMode ? 'Illustrative – not actual model inference' : 'Research estimate only'}
                      accent="navy"
                    />
                    <MetricCard
                      label="Processing Time"
                      value={`${activePredict.processing_time_ms} ms`}
                      accent="teal"
                    />
                    <MetricCard
                      label="Model Version"
                      value={activePredict.model_version || 'efficientnet_b0'}
                      accent="slate"
                    />
                  </div>

                  <SectionCard
                    title={demoMode ? '5-Class Probability Distribution (Synthetic Demo)' : '5-Class Probability Distribution'}
                    subtitle="Softmax model scores across DR grades"
                  >
                    <ResponsiveContainer width="100%" height={240}>
                      <BarChart data={activePredict.probabilities}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="class_name" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                        <Tooltip formatter={(v: number) => formatFixed(v, 4)} />
                        <Bar dataKey="probability" fill="#1e3a5f" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </SectionCard>

                  <SectionCard
                    title={demoMode ? 'Grad-CAM Demonstration (Illustrative – Not Actual Model Inference)' : 'Grad-CAM Explainability Visualization'}
                    subtitle={activePredict.gradcam.explanation_note}
                  >
                    <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                      <div className="text-center">
                        <img src={activePredict.gradcam.original_data_url} alt="Original" className="mx-auto rounded-lg border border-slate-200" />
                        <p className="mt-1.5 text-xs font-medium text-slate-700">Original (224×224)</p>
                      </div>
                      <div className="text-center">
                        <img src={activePredict.gradcam.heatmap_data_url} alt="Grad-CAM Heatmap" className="mx-auto rounded-lg border border-slate-200" />
                        <p className="mt-1.5 text-xs font-medium text-slate-700">Grad-CAM Heatmap</p>
                      </div>
                      <div className="text-center">
                        <img src={activePredict.gradcam.overlay_data_url} alt="Grad-CAM Overlay" className="mx-auto rounded-lg border border-slate-200" />
                        <p className="mt-1.5 text-xs font-medium text-slate-700">Overlay Visualization</p>
                      </div>
                    </div>
                  </SectionCard>
                </div>
              )}

              {activePredict.preview_data_url && (
                <SectionCard
                  title="Original vs. Preprocessed Model Input (224×224 RGB)"
                  subtitle={
                    activePredict.preprocessing
                      ? `Resized from ${activePredict.preprocessing.original_size} → ${activePredict.preprocessing.target_size} ${activePredict.preprocessing.color_space}, ${activePredict.preprocessing.normalization}, tensor ${activePredict.preprocessing.tensor_shape}`
                      : activePredict.quality.note
                  }
                >
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    {localPreviewUrl && !demoMode && (
                      <div className="text-center">
                        <img
                          src={localPreviewUrl}
                          alt="Original uploaded retinal image"
                          className="mx-auto h-56 w-56 rounded-lg border border-slate-200 object-contain bg-slate-50"
                        />
                        <p className="mt-1.5 text-xs font-medium text-slate-700">
                          Original ({activePredict.quality.width}×{activePredict.quality.height})
                        </p>
                      </div>
                    )}
                    <div className="text-center">
                      <img
                        src={activePredict.preview_data_url}
                        alt="Preprocessed 224x224 RGB input"
                        className="mx-auto h-56 w-56 rounded-lg border border-slate-200 object-cover"
                      />
                      <p className="mt-1.5 text-xs font-medium text-slate-700">Preprocessed Input (224×224 RGB)</p>
                    </div>
                  </div>
                </SectionCard>
              )}
            </div>
          )}
        </div>
      )}

      {tab === 'evaluation' && (
        <SectionCard
          title={demoMode ? 'Validation & Held-Out Test Evaluation Dashboard (Synthetic Demo Data)' : 'Validation & Held-Out Test Evaluation Dashboard'}
          subtitle={demoMode ? 'Illustrative evaluation metrics on synthetic demo data — not actual clinical validation' : 'Validation and untouched test metrics reported separately'}
        >
          {evalQuery.loading && !demoMode ? (
            <LoadingState />
          ) : activeEval?.status === 'ready' && activeEval.test_metrics ? (
            <div className="space-y-6">
              {activeEval.val_metrics && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold text-slate-700 uppercase">
                    Validation Split (n={activeEval.val_metrics.n_samples})
                  </h3>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                    <MetricCard label="Val Accuracy" value={formatFixed(activeEval.val_metrics.accuracy, 3)} accent="slate" />
                    <MetricCard
                      label="Val Balanced Acc"
                      value={formatFixed(activeEval.val_metrics.balanced_accuracy, 3, 'N/A')}
                      accent="slate"
                    />
                    <MetricCard label="Val QWK" value={formatFixed(activeEval.val_metrics.quadratic_weighted_kappa, 3)} accent="teal" />
                    <MetricCard label="Val Macro F1" value={formatFixed(activeEval.val_metrics.macro_f1, 3)} accent="slate" />
                    <MetricCard label="Val Macro Recall" value={formatFixed(activeEval.val_metrics.macro_recall, 3)} accent="slate" />
                    <MetricCard label="Val OvR AUC" value={formatFixed(activeEval.val_metrics.ovr_roc_auc, 3, 'N/A')} accent="teal" />
                  </div>
                </div>
              )}

              <div>
                <h3 className="mb-2 text-xs font-semibold text-slate-900 uppercase">
                  Held-Out Test Split (n={activeEval.test_metrics.n_samples}){demoMode ? ' — Synthetic Demo Data' : ''}
                </h3>
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
                  <MetricCard label="Test Accuracy" value={formatFixed(activeEval.test_metrics.accuracy, 3)} accent="navy" />
                  <MetricCard
                    label="Test Balanced Acc"
                    value={formatFixed(activeEval.test_metrics.balanced_accuracy, 3, 'N/A')}
                    accent="navy"
                  />
                  <MetricCard label="Test QWK" value={formatFixed(activeEval.test_metrics.quadratic_weighted_kappa, 3)} accent="teal" />
                  <MetricCard label="Test Macro F1" value={formatFixed(activeEval.test_metrics.macro_f1, 3)} accent="navy" />
                  <MetricCard label="Test Macro Recall" value={formatFixed(activeEval.test_metrics.macro_recall, 3)} accent="slate" />
                  <MetricCard
                    label="Test OvR ROC-AUC"
                    value={formatFixed(activeEval.test_metrics.ovr_roc_auc, 3, 'N/A')}
                    accent="teal"
                  />
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Class</th>
                      <th className="px-2 py-2 font-medium">Support</th>
                      <th className="px-2 py-2 font-medium">Precision</th>
                      <th className="px-2 py-2 font-medium">Recall</th>
                      <th className="px-2 py-2 font-medium">F1-score</th>
                      <th className="pl-2 py-2 font-medium">OvR ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeEval.test_metrics.per_class.map((c) => (
                      <tr key={c.class_id}>
                        <td className="py-2 pr-3 font-medium text-slate-900">{c.class_id} – {c.class_name}</td>
                        <td className="px-2 py-2 font-mono">{c.support}</td>
                        <td className="px-2 py-2 font-mono">{formatFixed(c.precision, 3)}</td>
                        <td className="px-2 py-2 font-mono">{formatFixed(c.recall, 3)}</td>
                        <td className="px-2 py-2 font-mono">{formatFixed(c.f1, 3)}</td>
                        <td className="pl-2 py-2 font-mono">{formatFixed(c.roc_auc, 3, 'N/A')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {activeEval.history && activeEval.history.length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold text-slate-800">
                    Training &amp; Validation Loss Curve{demoMode ? ' (Synthetic Demo Data)' : ''}
                  </h3>
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={activeEval.history}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#0f172a" strokeWidth={2} />
                        <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#0d9488" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {activeEval.test_metrics.confusion_matrix && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold text-slate-800">
                    5×5 Test Confusion Matrix (Rows = Actual, Cols = Predicted){demoMode ? ' — Synthetic Demo Data' : ''}
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="border-collapse text-center font-mono text-xs">
                      <thead>
                        <tr>
                          <th className="border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-slate-500">Actual \ Pred</th>
                          {[0, 1, 2, 3, 4].map((c) => (
                            <th key={c} className="border border-slate-200 bg-slate-50 px-3 py-1.5 text-slate-700">{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {activeEval.test_metrics.confusion_matrix.map((row, rIdx) => (
                          <tr key={rIdx}>
                            <td className="border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-semibold text-slate-700">{rIdx}</td>
                            {row.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className={`border border-slate-200 px-3 py-1.5 ${
                                  rIdx === cIdx ? 'bg-teal-50 font-bold text-teal-900' : 'text-slate-700'
                                }`}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex items-start gap-2.5 rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-700">
              <Eye className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
              <p>{evalQuery.data?.message || 'Evaluation metrics pending model training.'}</p>
            </div>
          )}
        </SectionCard>
      )}

      {tab === 'robustness' && (
        <SectionCard
          title={demoMode ? 'Image Quality & Perturbation Robustness (Synthetic Demo Data)' : 'Image Quality & Perturbation Robustness'}
          subtitle="Upload an image in the 'Retinal Analysis & Grad-CAM' tab to inspect measured quality degradation under blur, exposure, contrast, and JPEG compression."
        >
          {activeRob ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-600">{activeRob.note}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Perturbation Condition</th>
                      <th className="px-2 py-2 font-medium">Blur (Laplacian Var)</th>
                      <th className="px-2 py-2 font-medium">Brightness</th>
                      <th className="px-2 py-2 font-medium">Contrast</th>
                      <th className="pl-2 py-2 font-medium">Model Stability</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeRob.conditions.map((c) => (
                      <tr key={c.condition}>
                        <td className="py-2 pr-3 font-medium text-slate-900">{c.condition}</td>
                        <td className="px-2 py-2 font-mono">{c.blur_laplacian_var}</td>
                        <td className="px-2 py-2 font-mono">{c.brightness_mean}</td>
                        <td className="px-2 py-2 font-mono">{c.contrast_std}</td>
                        <td className="pl-2 py-2 font-mono">
                          {c.predicted_label ? `${c.predicted_label} (${c.stable_vs_original ? 'Stable' : 'Flipped'})` : 'Pending trained model'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-600">No image uploaded yet. Use the Retinal Analysis tab to upload a JPG/PNG image.</p>
          )}
        </SectionCard>
      )}

      {tab === 'experiments' && (
        <SectionCard
          title="Vision Experiment History"
          subtitle="Logged EfficientNet-B0 training runs"
          action={
            <a
              href={api.exportVisionExperimentsUrl()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              Export JSON
            </a>
          }
        >
          {expQuery.data?.experiments?.length ? (
            <div className="space-y-4">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Experiment ID</th>
                      <th className="px-2 py-2 font-medium">Architecture</th>
                      <th className="px-2 py-2 font-medium">Seed / Size</th>
                      <th className="px-2 py-2 font-medium">Best Val QWK</th>
                      <th className="px-2 py-2 font-medium">Test Acc</th>
                      <th className="px-2 py-2 font-medium">Test QWK</th>
                      <th className="pl-2 py-2 font-medium">Dataset Hash</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {expQuery.data.experiments.map((exp, idx) => (
                      <tr key={exp.experiment_id ?? idx}>
                        <td className="py-2 pr-3 font-mono font-medium text-slate-900">{exp.experiment_id ?? exp.model_version}</td>
                        <td className="px-2 py-2 text-slate-700">{exp.architecture ?? 'EfficientNet-B0'}</td>
                        <td className="px-2 py-2 font-mono">{exp.seed ?? 42} / {exp.image_size ?? 224}px</td>
                        <td className="px-2 py-2 font-mono">{formatFixed(exp.best_val_qwk, 3, 'n/a')}</td>
                        <td className="px-2 py-2 font-mono">{formatFixed(exp.test_metrics?.accuracy, 3, 'n/a')}</td>
                        <td className="px-2 py-2 font-mono font-semibold">{formatFixed(exp.test_metrics?.quadratic_weighted_kappa, 3, 'n/a')}</td>
                        <td className="pl-2 py-2 font-mono text-slate-500">{exp.dataset_sha256?.slice(0, 12) ?? 'n/a'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <details className="rounded border border-slate-200 bg-slate-50 p-3 text-xs">
                <summary className="cursor-pointer font-medium text-slate-700">Raw Experiment Registry JSON</summary>
                <pre className="mt-2 overflow-x-auto font-mono text-[11px] text-slate-800">
                  {JSON.stringify(expQuery.data.experiments, null, 2)}
                </pre>
              </details>

              {expQuery.data.experiments.length >= 2 && (
                <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 text-xs space-y-3">
                  <div className="font-semibold text-slate-900">Compare Completed Experiments</div>
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      value={expA}
                      onChange={(e) => setExpA(e.target.value)}
                      className="rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    >
                      {expQuery.data.experiments.map((exp, i) => (
                        <option key={`a-${exp.experiment_id ?? i}`} value={exp.experiment_id ?? ''}>
                          {exp.experiment_id ?? exp.model_version}
                        </option>
                      ))}
                    </select>
                    <span className="text-slate-500">vs.</span>
                    <select
                      value={expB}
                      onChange={(e) => setExpB(e.target.value)}
                      className="rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    >
                      {expQuery.data.experiments.map((exp, i) => (
                        <option key={`b-${exp.experiment_id ?? i}`} value={exp.experiment_id ?? ''}>
                          {exp.experiment_id ?? exp.model_version}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={handleCompareExperiments}
                      className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Compare
                    </button>
                  </div>
                  {compareErr && <p className="text-rose-700">{compareErr}</p>}
                  {compareRes && (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
                      {Object.entries(compareRes.test_metric_deltas_b_minus_a).map(([metric, delta]) => (
                        <div key={metric} className="rounded border border-slate-200 bg-white p-2">
                          <div className="text-[10px] text-slate-500 uppercase">{metric.replace(/_/g, ' ')}</div>
                          <div className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                            {formatSignedFixed(delta, 4, 'N/A')}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-600">
              No vision training experiments recorded yet. Run <code className="rounded bg-slate-100 px-1">python -m src.vision.train</code> after placing the APTOS 2019 dataset.
            </p>
          )}
        </SectionCard>
      )}
    </div>
  );
}
