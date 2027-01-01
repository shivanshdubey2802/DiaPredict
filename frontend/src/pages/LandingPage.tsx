import {
  Activity,
  ArrowRight,
  Bot,
  BrainCircuit,
  CheckCircle2,
  Database,
  Eye,
  GitBranch,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import { RESEARCH_DISCLAIMER } from '../components/Disclaimer';

const FEATURES = [
  {
    icon: Database,
    tag: 'Data Pipeline',
    title: 'Dynamic Dataset Pipeline',
    desc: 'Upload validated CSV cohorts or load Pima / CDC BRFSS reference datasets with leakage-free training-split imputation and scaling.',
  },
  {
    icon: BrainCircuit,
    tag: 'Explainability',
    title: 'Explainable AI & Calibration',
    desc: 'Exact interventional Shapley values, permutation importance, Brier calibration curves, and interactive what-if sensitivity.',
  },
  {
    icon: ShieldCheck,
    tag: 'Reliability',
    title: 'Robustness, Efficiency & Drift Labs',
    desc: 'Multi-seed Gaussian noise & missingness stress tests, latency/memory benchmarks, and PSI + KS covariate drift monitoring.',
  },
  {
    icon: Eye,
    tag: 'Computer Vision',
    title: 'Computer Vision Research Lab',
    desc: 'Independent PyTorch EfficientNet-B0 pipeline for 5-class diabetic retinopathy grading on APTOS 2019 with Grad-CAM overlays.',
  },
  {
    icon: Bot,
    tag: 'Orchestration',
    title: 'Agentic AI Research Assistant',
    desc: 'Tool-using multi-agent orchestrator with grounded RAG retrieval, permission gates, and persistent audit logging.',
  },
  {
    icon: Activity,
    tag: 'Reproducibility',
    title: 'Reproducible Experiment Registry',
    desc: 'Track dataset SHA-256 hashes, random seeds, hyperparameters, and export Model Cards and research reports in CSV/JSON/PDF.',
  },
];

const PIPELINE_MODULES = [
  {
    icon: Layers,
    name: 'Tabular Risk & XAI Engine',
    detail: 'Leakage-free scikit-learn pipelines · Shapley & calibration',
    badge: 'Tabular ML',
  },
  {
    icon: Eye,
    name: 'Retinal Imaging Pipeline',
    detail: 'EfficientNet-B0 (APTOS 2019) · 5-class DR & Grad-CAM',
    badge: 'Vision Lab',
  },
  {
    icon: Bot,
    name: 'Multi-Agent Research Orchestrator',
    detail: 'Read-only & gated tools · Grounded RAG + audit trail',
    badge: 'Agentic AI',
  },
];

export function LandingPage({
  onLogin,
  onSignup,
}: {
  onLogin: () => void;
  onSignup: () => void;
}) {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-xs font-bold tracking-tight text-white shadow-xs ring-1 ring-teal-500/30">
              DP
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-slate-900">DiaPredict</div>
              <div className="text-[11px] font-medium text-slate-500">Explainable Health Analytics</div>
            </div>
          </div>

          <nav className="hidden items-center gap-6 text-xs font-medium text-slate-600 md:flex">
            <a href="#capabilities" className="transition hover:text-slate-900">
              Capabilities
            </a>
            <a href="#architecture" className="transition hover:text-slate-900">
              Architecture
            </a>
            <a href="#scope" className="transition hover:text-slate-900">
              Research Scope
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onLogin}
              className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 hover:text-slate-900"
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={onSignup}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-slate-800"
            >
              Get Started <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-14 px-4 py-10 sm:px-6 sm:py-14">
        {/* Two-Column Hero Section */}
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-10 lg:p-12">
          <div className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
            {/* Left Column: Value Proposition & CTAs */}
            <div className="lg:col-span-7">
              <div className="inline-flex items-center gap-2 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-[11px] font-semibold text-teal-800">
                <span className="h-1.5 w-1.5 rounded-full bg-teal-600" />
                Reproducible Healthcare ML &amp; Explainable AI Platform
              </div>

              <h1 className="mt-5 text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl lg:text-[42px] lg:leading-[1.15]">
                Explainable Diabetes Risk &amp; Retinal Analytics Research
              </h1>

              <p className="mt-4 max-w-xl text-sm leading-relaxed text-slate-600 sm:text-[15px]">
                An end-to-end research environment uniting leakage-free tabular risk modeling, post-hoc Shapley
                explainability, robustness &amp; covariate drift auditing, independent EfficientNet-B0 retinal imaging,
                and a tool-using Agentic AI orchestrator.
              </p>

              <div className="mt-7 flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={onSignup}
                  className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-slate-800"
                >
                  Get Started <ArrowRight className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={onLogin}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-5 py-2.5 text-sm font-semibold text-slate-800 transition hover:bg-slate-50"
                >
                  Sign In to Workspace
                </button>
              </div>

              <div className="mt-8 grid grid-cols-1 gap-3 border-t border-slate-100 pt-6 sm:grid-cols-3">
                {[
                  'Leakage-free train/test splits',
                  'SHA-256 experiment registry',
                  'Separate tabular & vision ML',
                ].map((item) => (
                  <div key={item} className="flex items-center gap-2 text-xs font-medium text-slate-600">
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-teal-600" />
                    <span>{item}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Right Column: Healthcare AI Architecture Preview */}
            <div id="architecture" className="lg:col-span-5">
              <div className="rounded-xl border border-slate-200 bg-slate-900 p-5 text-white shadow-md">
                <div className="flex items-center justify-between border-b border-slate-800 pb-3.5">
                  <div className="flex items-center gap-2">
                    <GitBranch className="h-4 w-4 text-teal-400" />
                    <span className="text-xs font-semibold tracking-tight text-white">
                      DiaPredict Research Architecture
                    </span>
                  </div>
                  <span className="rounded-full bg-teal-500/15 px-2.5 py-0.5 text-[10px] font-semibold text-teal-300 ring-1 ring-teal-400/30">
                    FastAPI + PyTorch
                  </span>
                </div>

                <div className="mt-4 space-y-3">
                  {PIPELINE_MODULES.map((mod) => {
                    const Icon = mod.icon;
                    return (
                      <div
                        key={mod.name}
                        className="flex items-start gap-3 rounded-lg border border-slate-800 bg-slate-800/60 p-3.5"
                      >
                        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-teal-500/15 text-teal-300 ring-1 ring-teal-400/25">
                          <Icon className="h-4 w-4" />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-2">
                            <div className="truncate text-xs font-semibold text-white">{mod.name}</div>
                            <span className="shrink-0 rounded bg-slate-700/80 px-1.5 py-0.5 text-[10px] font-medium text-slate-200">
                              {mod.badge}
                            </span>
                          </div>
                          <p className="mt-1 text-[11px] leading-relaxed text-slate-300">{mod.detail}</p>
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="mt-4 flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3.5 py-2.5 text-[11px] text-slate-300">
                  <span>Authenticated Workspace</span>
                  <span className="font-mono text-teal-300">14 Research Modules</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Key Research Capabilities */}
        <section id="capabilities">
          <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <span className="text-[11px] font-semibold tracking-wider text-teal-700 uppercase">
                Platform Modules
              </span>
              <h2 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">
                Key Research Capabilities
              </h2>
            </div>
            <p className="text-xs text-slate-600">
              Built with React, TypeScript, Tailwind CSS, FastAPI, scikit-learn, and PyTorch.
            </p>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map((f) => {
              const Icon = f.icon;
              return (
                <div
                  key={f.title}
                  className="group rounded-xl border border-slate-200/90 bg-white p-6 shadow-xs transition hover:border-teal-300/80 hover:shadow-md"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-slate-900 text-teal-300 shadow-xs transition group-hover:bg-teal-700 group-hover:text-white">
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold text-slate-600">
                      {f.tag}
                    </span>
                  </div>
                  <h3 className="mt-4 text-sm font-semibold text-slate-900">{f.title}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-slate-600">{f.desc}</p>
                </div>
              );
            })}
          </div>
        </section>

        {/* Research & Educational Scope */}
        <section
          id="scope"
          className="rounded-xl border border-amber-200/90 bg-amber-50/70 p-4 text-xs leading-relaxed text-slate-700 sm:p-5"
        >
          <strong className="text-amber-900">Research &amp; Educational Scope:</strong> {RESEARCH_DISCLAIMER}
        </section>
      </main>
    </div>
  );
}
