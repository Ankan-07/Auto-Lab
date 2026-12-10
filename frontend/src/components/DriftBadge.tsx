export interface ModelDrift {
  drift_detected?: boolean
  drift_last_checked?: string | null
  drift_report?: {
    status?: 'ok' | 'insufficient_samples' | 'baseline_unavailable'
    drifted_features?: string[]
    samples_checked?: number | null
    computed_at?: string
  } | null
}

export default function DriftBadge({ model }: { model: ModelDrift }) {
  const { drift_detected: detected, drift_report: report } = model
  const labels = {
    ok: 'No drift detected',
    insufficient_samples: 'Too little drift data',
    baseline_unavailable: 'Drift baseline unavailable',
  }
  const label = detected ? 'Input drift detected' : report?.status ? labels[report.status] : 'Drift check pending'
  const checkedAt = report?.computed_at || model.drift_last_checked
  const detail = [
    report?.drifted_features?.length ? `Shifted features: ${report.drifted_features.join(', ')}` : '',
    report?.samples_checked != null ? `${report.samples_checked} API predictions in the last 7 days` : '',
    checkedAt ? `Last checked ${new Date(checkedAt).toLocaleString()}` : '',
  ].filter(Boolean).join(' · ')

  return (
    <span
      title={detail || undefined}
      style={{
        color: detected ? '#92400E' : 'var(--text-3)',
        backgroundColor: detected ? '#FEF3C7' : 'var(--surface-2)',
        borderColor: detected ? '#FCD34D' : 'var(--border)',
      }}
      className="inline-block rounded-full border px-2 py-0.5 text-xs font-medium"
    >
      {label}
      {detail && <span className="sr-only">. {detail}</span>}
    </span>
  )
}
