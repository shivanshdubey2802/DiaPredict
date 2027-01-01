/**
 * Safely format a numeric value (or numeric string) to fixed decimal places.
 * Returns fallback ('—' by default) for null, undefined, NaN, Infinity, or non-numeric values.
 */
export function formatFixed(
  value: unknown,
  decimals = 3,
  fallback = 'N/A',
): string {
  if (value === null || value === undefined || value === '') {
    return fallback;
  }
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) {
    return fallback;
  }
  return num.toFixed(decimals);
}

/**
 * Safely format a mean ± std pair.
 */
export function formatMeanStd(
  mean: unknown,
  std: unknown,
  decimals = 3,
  fallback = 'N/A',
): string {
  const m = formatFixed(mean, decimals, '');
  if (!m) return fallback;
  const s = formatFixed(std, decimals, '');
  return s ? `${m} ± ${s}` : m;
}

/**
 * Safely format a signed numeric value with explicit '+' for positive numbers.
 */
export function formatSignedFixed(
  value: unknown,
  decimals = 4,
  fallback = 'N/A',
): string {
  if (value === null || value === undefined || value === '') {
    return fallback;
  }
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) {
    return fallback;
  }
  return num > 0 ? `+${num.toFixed(decimals)}` : num.toFixed(decimals);
}
