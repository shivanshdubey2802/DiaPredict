import {
  AgeGroupChart,
  CorrelationHeatmap,
  GlucoseBmiScatterChart,
  OutcomeHistogramChart,
  OutcomePieChart,
} from '../charts/ResearchCharts';
import { ErrorState, LoadingState, MetricCard, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed } from '../utils/format';

export function HealthAnalyticsPage() {
  const { data, loading, error, reload } = useAsync(() => api.getAnalytics(), []);

  if (loading) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to load analytics'} onRetry={reload} />;

  const {
    schema_mode = 'pima',
    dataset_name,
    display_features = ['Glucose', 'BMI', 'Age', 'BloodPressure', 'Insulin'],
    bmi_histogram_label = 'BMI',
    summary,
    by_outcome,
    age_groups,
    glucose_histogram,
    bmi_histogram,
    glucose_bmi_scatter,
    correlation_matrix,
    correlation_with_outcome,
  } = data;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Health Analytics</h1>
        <p className="mt-1 text-sm text-slate-600">
          {schema_mode === 'pima'
            ? 'Cohort summaries, age-group prevalence, glucose/BMI distributions, and correlation analysis (invalid zeros excluded).'
            : `Dynamic cohort summaries, distributions, and feature correlations for ${dataset_name ?? 'the active dataset'}.`}
        </p>
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <MetricCard label="Total Records" value={summary.total.toLocaleString()} accent="navy" />
        <MetricCard label="Diabetes-Positive" value={summary.positive.toLocaleString()} sublabel={`${summary.positive_pct}%`} accent="red" />
        <MetricCard label="Diabetes-Negative" value={summary.negative.toLocaleString()} accent="teal" />
        <MetricCard
          label={summary.avg_glucose != null ? 'Mean Glucose' : 'Top Correlated Feature'}
          value={
            summary.avg_glucose != null
              ? `${summary.avg_glucose} mg/dL`
              : (correlation_with_outcome[0]?.feature ?? 'N/A')
          }
          sublabel={
            summary.avg_glucose != null
              ? 'Measured values only'
              : correlation_with_outcome[0]
                ? `r = ${formatFixed(correlation_with_outcome[0].correlation, 3)}`
                : undefined
          }
          accent="navy"
        />
        <MetricCard
          label={summary.avg_bmi != null ? 'Mean BMI' : 'Cohort Features'}
          value={summary.avg_bmi != null ? `${summary.avg_bmi}` : display_features.length}
          sublabel={summary.avg_age != null ? `Mean age/cat ${summary.avg_age}` : undefined}
          accent="slate"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Class Balance" subtitle="Outcome distribution">
          <OutcomePieChart positive={summary.positive} negative={summary.negative} />
        </SectionCard>

        <SectionCard
          title="Mean Values by Outcome"
          subtitle={schema_mode === 'pima' ? 'Invalid zeros excluded before averaging' : 'Observed cohort means by target class'}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Outcome</th>
                  {display_features.map((f) => (
                    <th key={f} className="px-2 py-2 font-medium">{f}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {by_outcome.map((row, idx) => (
                  <tr key={String(row.outcome_label ?? idx)}>
                    <td className="py-2.5 pr-3 font-medium text-slate-900">{String(row.outcome_label)}</td>
                    {display_features.map((f) => (
                      <td key={f} className="px-2 py-2.5 font-mono">{row[f] ?? 'N/A'}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>

      {age_groups.length > 0 && (
        <SectionCard title="Age-Group Analysis" subtitle="Diabetes-positive rate and sample count across age brackets/categories">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <AgeGroupChart data={age_groups} />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Age Group</th>
                    <th className="px-2 py-2 font-medium">Records</th>
                    <th className="px-2 py-2 font-medium">Positives</th>
                    <th className="px-2 py-2 font-medium">Positive Rate</th>
                    {schema_mode === 'pima' && <th className="px-2 py-2 font-medium">Avg Glucose</th>}
                    <th className="pl-2 py-2 font-medium">Avg BMI</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {age_groups.map((g) => (
                    <tr key={g['Age group']}>
                      <td className="py-2 pr-3 font-medium text-slate-900">{g['Age group']}</td>
                      <td className="px-2 py-2 font-mono">{g.records}</td>
                      <td className="px-2 py-2 font-mono">{g.positives}</td>
                      <td className="px-2 py-2 font-mono">{formatFixed(g.positive_rate_pct, 1)}%</td>
                      {schema_mode === 'pima' && (
                        <td className="px-2 py-2 font-mono">{formatFixed(g.avg_glucose, 1, 'N/A')}</td>
                      )}
                      <td className="pl-2 py-2 font-mono">{formatFixed(g.avg_bmi, 1, 'N/A')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </SectionCard>
      )}

      <div className={`grid grid-cols-1 gap-6 ${glucose_histogram.length > 0 ? 'lg:grid-cols-2' : ''}`}>
        {glucose_histogram.length > 0 && (
          <SectionCard title="Glucose Distribution by Outcome" subtitle="Measured plasma glucose (mg/dL)">
            <OutcomeHistogramChart data={glucose_histogram} xLabel="Glucose (mg/dL)" />
          </SectionCard>
        )}
        {bmi_histogram.length > 0 && (
          <SectionCard title={`${bmi_histogram_label} Distribution by Outcome`} subtitle="Distribution across negative vs. positive outcome">
            <OutcomeHistogramChart data={bmi_histogram} xLabel={bmi_histogram_label} />
          </SectionCard>
        )}
      </div>

      {glucose_bmi_scatter.length > 0 && (
        <SectionCard title="Glucose vs. BMI Scatter" subtitle="Joint distribution coloured by outcome (measured pairs only)">
          <GlucoseBmiScatterChart data={glucose_bmi_scatter} />
        </SectionCard>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <SectionCard title="Correlation Matrix" subtitle="Pearson correlation (invalid zeros excluded)">
            <CorrelationHeatmap matrix={correlation_matrix} />
          </SectionCard>
        </div>
        <SectionCard title="Correlation with Outcome" subtitle="Association strength (not causation)">
          <div className="space-y-2">
            {correlation_with_outcome.map((item) => (
              <div key={item.feature} className="flex items-center justify-between border-b border-slate-100 pb-1.5 text-xs">
                <span className="font-medium text-slate-800">{item.feature}</span>
                <span className="font-mono font-semibold text-slate-900">{formatFixed(item.correlation, 3)}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
            Correlation measures linear co-variation in this dataset and does not establish biological causation.
          </p>
        </SectionCard>
      </div>
    </div>
  );
}
