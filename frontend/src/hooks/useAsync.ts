import { useCallback, useEffect, useState } from 'react';

export function useAsync<T>(
  fn: (signal: AbortSignal) => Promise<T>,
  deps: unknown[] = [],
  enabled = true,
) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const controller = signal ? null : new AbortController();
      const activeSignal = signal ?? controller!.signal;
      const result = await fn(activeSignal);
      if (!activeSignal.aborted) {
        setData(result);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setError(err instanceof Error ? err.message : 'Unexpected error');
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled]);

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    void run(controller.signal);
    return () => controller.abort();
  }, [run, enabled]);

  return { data, loading, error, reload: () => void run() };
}
