import { Suspense, lazy, useState, type ReactNode } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  BrainCircuit,
  CheckCircle2,
  Eye,
  EyeOff,
  FlaskConical,
  Loader2,
  Lock,
  Mail,
  ShieldCheck,
  User,
} from 'lucide-react';
import { api, setAuthToken } from '../services/api';
import type { AuthUser } from '../types/api';

const Medical3DScene = lazy(() =>
  import('../components/Medical3DScene').then((m) => ({ default: m.Medical3DScene })),
);

function AuthSplitShell({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-dvh w-full flex-col bg-white lg:h-dvh lg:flex-row lg:overflow-hidden">
      {/* Left Column: DiaPredict Branding, Research Headline & Subtle 3D Visual */}
      <section className="relative flex flex-col justify-between overflow-hidden bg-slate-900 px-6 py-7 text-white sm:px-10 sm:py-9 lg:h-full lg:w-[54%] lg:px-12 lg:py-10">
        <div className="pointer-events-none absolute -top-24 -left-24 h-72 w-72 rounded-full bg-teal-500/15 blur-3xl" />
        <div className="pointer-events-none absolute -right-24 -bottom-24 h-72 w-72 rounded-full bg-cyan-500/10 blur-3xl" />

        <div className="relative z-10 flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-teal-500/20 text-xs font-bold text-teal-300 ring-1 ring-teal-400/40">
            DP
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">DiaPredict</div>
            <div className="text-[11px] text-slate-300">Explainable Health Analytics</div>
          </div>
        </div>

        <div className="relative z-10 my-4 h-[210px] w-full sm:h-[260px] lg:my-2 lg:min-h-[240px] lg:flex-1">
          <Suspense
            fallback={
              <div className="flex h-full items-center justify-center text-xs text-slate-400">
                Initializing 3D medical visualization...
              </div>
            }
          >
            <Medical3DScene />
          </Suspense>
        </div>

        <div className="relative z-10 space-y-4">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl xl:text-3xl">
              Understand Health. Predict Smarter.
            </h2>
            <p className="mt-1.5 max-w-lg text-xs leading-relaxed text-slate-300 sm:text-sm">
              Explainable AI-powered diabetes risk and retinal imaging analytics for reproducible research and education.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {[
              { icon: BrainCircuit, label: 'Explainable AI' },
              { icon: ShieldCheck, label: 'Risk Analytics' },
              { icon: FlaskConical, label: 'Research-driven ML' },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <span
                  key={item.label}
                  className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800/80 px-3 py-1 text-[11px] font-medium text-slate-200"
                >
                  <Icon className="h-3.5 w-3.5 text-teal-400" />
                  {item.label}
                </span>
              );
            })}
          </div>
        </div>
      </section>

      {/* Right Column: Clean White Auth Form Panel */}
      <section className="flex flex-1 items-center justify-center bg-white px-6 py-8 sm:px-10 lg:h-full lg:w-[46%] lg:overflow-y-auto lg:px-12">
        <div className="mx-auto w-full max-w-md">{children}</div>
      </section>
    </div>
  );
}

export function LoginPage({
  onSuccess,
  onSwitchSignup,
  onBack,
}: {
  onSuccess: (user: AuthUser) => void;
  onSwitchSignup: () => void;
  onBack: () => void;
}) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSuccessMsg(null);
    if (!email.trim() || !password) {
      setError('Email and password are required.');
      return;
    }
    setBusy(true);
    try {
      const res = await api.login(email.trim(), password);
      setAuthToken(res.access_token);
      setSuccessMsg('Signed in successfully. Opening workspace...');
      onSuccess(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign in failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthSplitShell>
      <button
        type="button"
        onClick={onBack}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 transition hover:text-slate-900"
      >
        <ArrowLeft className="h-3.5 w-3.5" /> Back to Home
      </button>

      <div className="mt-6">
        <div className="mb-3 inline-flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-[11px] font-bold tracking-tight text-teal-300 ring-1 ring-teal-500/30">
            DP
          </div>
          <span className="text-xs font-semibold tracking-tight text-slate-700">DiaPredict</span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Sign in to DiaPredict</h1>
        <p className="mt-1.5 text-xs text-slate-500">Access your explainable ML research workspace</p>
      </div>

      <form onSubmit={handleSubmit} className="mt-6 space-y-4">
        <div>
          <label htmlFor="login-email" className="block text-xs font-semibold text-slate-700">
            Email Address
          </label>
          <div className="relative mt-1.5">
            <Mail className="pointer-events-none absolute top-3 left-3.5 h-4 w-4 text-slate-400" />
            <input
              id="login-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@institution.edu"
              className="h-10 w-full rounded-lg border border-slate-300 bg-white pr-3 pl-10 text-sm text-slate-900 placeholder:text-slate-400 transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 focus:outline-none"
            />
          </div>
        </div>

        <div>
          <label htmlFor="login-password" className="block text-xs font-semibold text-slate-700">
            Password
          </label>
          <div className="relative mt-1.5">
            <Lock className="pointer-events-none absolute top-3 left-3.5 h-4 w-4 text-slate-400" />
            <input
              id="login-password"
              type={showPassword ? 'text' : 'password'}
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter your password"
              className="h-10 w-full rounded-lg border border-slate-300 bg-white pr-10 pl-10 text-sm text-slate-900 placeholder:text-slate-400 transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 focus:outline-none"
            />
            <button
              type="button"
              aria-label={showPassword ? 'Hide password' : 'Show password'}
              onClick={() => setShowPassword((v) => !v)}
              className="absolute top-2.5 right-2.5 rounded-md p-1 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
            >
              {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-800"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        )}

        {successMsg && (
          <div
            role="status"
            className="flex items-start gap-2 rounded-lg border border-teal-200 bg-teal-50 px-3 py-2.5 text-xs text-teal-900"
          >
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
            <span>{successMsg}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={busy}
          className="inline-flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-slate-900 text-sm font-semibold text-white shadow-xs transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {busy && <Loader2 className="h-4 w-4 animate-spin" />}
          {busy ? 'Signing in...' : 'Sign In'}
        </button>
      </form>

      <p className="mt-6 border-t border-slate-100 pt-5 text-center text-xs text-slate-600">
        Need an account?{' '}
        <button type="button" onClick={onSwitchSignup} className="font-semibold text-teal-700 hover:underline">
          Create Account
        </button>
      </p>
    </AuthSplitShell>
  );
}

export function SignupPage({
  onSuccess,
  onSwitchLogin,
  onBack,
}: {
  onSuccess: (user: AuthUser) => void;
  onSwitchLogin: () => void;
  onBack: () => void;
}) {
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSuccessMsg(null);
    if (fullName.trim().length < 2) {
      setError('Full name must be at least 2 characters.');
      return;
    }
    if (!email.includes('@')) {
      setError('Please enter a valid email address.');
      return;
    }
    if (password.length < 8) {
      setError('Password must be at least 8 characters long.');
      return;
    }
    setBusy(true);
    try {
      const res = await api.register(email.trim(), password, fullName.trim());
      setAuthToken(res.access_token);
      setSuccessMsg('Account created successfully. Opening workspace...');
      onSuccess(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Account creation failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthSplitShell>
      <button
        type="button"
        onClick={onBack}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 transition hover:text-slate-900"
      >
        <ArrowLeft className="h-3.5 w-3.5" /> Back to Home
      </button>

      <div className="mt-6">
        <div className="mb-3 inline-flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-[11px] font-bold tracking-tight text-teal-300 ring-1 ring-teal-500/30">
            DP
          </div>
          <span className="text-xs font-semibold tracking-tight text-slate-700">DiaPredict</span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Create DiaPredict Account</h1>
        <p className="mt-1.5 text-xs text-slate-500">Register to access analytics, Vision Lab &amp; Agentic AI</p>
      </div>

      <form onSubmit={handleSubmit} className="mt-6 space-y-4">
        <div>
          <label htmlFor="signup-name" className="block text-xs font-semibold text-slate-700">
            Full Name
          </label>
          <div className="relative mt-1.5">
            <User className="pointer-events-none absolute top-3 left-3.5 h-4 w-4 text-slate-400" />
            <input
              id="signup-name"
              type="text"
              autoComplete="name"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Dr. Jane Doe"
              className="h-10 w-full rounded-lg border border-slate-300 bg-white pr-3 pl-10 text-sm text-slate-900 placeholder:text-slate-400 transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 focus:outline-none"
            />
          </div>
        </div>

        <div>
          <label htmlFor="signup-email" className="block text-xs font-semibold text-slate-700">
            Email Address
          </label>
          <div className="relative mt-1.5">
            <Mail className="pointer-events-none absolute top-3 left-3.5 h-4 w-4 text-slate-400" />
            <input
              id="signup-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@institution.edu"
              className="h-10 w-full rounded-lg border border-slate-300 bg-white pr-3 pl-10 text-sm text-slate-900 placeholder:text-slate-400 transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 focus:outline-none"
            />
          </div>
        </div>

        <div>
          <label htmlFor="signup-password" className="block text-xs font-semibold text-slate-700">
            Password (minimum 8 characters)
          </label>
          <div className="relative mt-1.5">
            <Lock className="pointer-events-none absolute top-3 left-3.5 h-4 w-4 text-slate-400" />
            <input
              id="signup-password"
              type={showPassword ? 'text' : 'password'}
              autoComplete="new-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Create a strong password"
              className="h-10 w-full rounded-lg border border-slate-300 bg-white pr-10 pl-10 text-sm text-slate-900 placeholder:text-slate-400 transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 focus:outline-none"
            />
            <button
              type="button"
              aria-label={showPassword ? 'Hide password' : 'Show password'}
              onClick={() => setShowPassword((v) => !v)}
              className="absolute top-2.5 right-2.5 rounded-md p-1 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
            >
              {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-800"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        )}

        {successMsg && (
          <div
            role="status"
            className="flex items-start gap-2 rounded-lg border border-teal-200 bg-teal-50 px-3 py-2.5 text-xs text-teal-900"
          >
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
            <span>{successMsg}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={busy}
          className="inline-flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-slate-900 text-sm font-semibold text-white shadow-xs transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {busy && <Loader2 className="h-4 w-4 animate-spin" />}
          {busy ? 'Creating Account...' : 'Create Account'}
        </button>
      </form>

      <p className="mt-6 border-t border-slate-100 pt-5 text-center text-xs text-slate-600">
        Already have an account?{' '}
        <button type="button" onClick={onSwitchLogin} className="font-semibold text-teal-700 hover:underline">
          Sign In
        </button>
      </p>
    </AuthSplitShell>
  );
}
