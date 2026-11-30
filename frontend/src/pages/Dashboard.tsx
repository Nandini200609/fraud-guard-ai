import { Link } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ArrowRight, Cpu, Database, Info, Layers, ShieldAlert, Sliders } from 'lucide-react'
import { getDashboardStats } from '../services/api'
import { useAsync } from '../hooks/useAsync'
import { ErrorBox, PageHead, SourceBadge, Spinner } from '../components/ui'
import type { ModelDashboardStats } from '../types'

const ax = { stroke: '#8A96B2', fontSize: 11, tickLine: false, axisLine: false } as const

const Panel = ({
  t,
  sub,
  children,
}: {
  t: string
  sub?: string
  children: React.ReactNode
}) => (
  <div className="card flex flex-col justify-between">
    <div className="mb-3">
      <h3 className="text-sm font-semibold text-white">{t}</h3>
      {sub && <p className="mt-0.5 text-xs text-mute">{sub}</p>}
    </div>
    <div className="h-64 w-full">{children}</div>
  </div>
)

export default function Dashboard() {
  const { data, error, loading, retry } = useAsync(getDashboardStats)

  if (loading) return <Spinner label="Loading model intelligence" />
  if (error || !data) return <ErrorBox message={error ?? 'No data'} onRetry={retry} />

  // s is guaranteed to conform to ModelDashboardStats via our backend /stats or fallback
  const s = data.data as ModelDashboardStats
  const vm = s.validation_metrics
  const cand = s.candidate_threshold
  const cm = cand.confusion_matrix
  const mi = s.model_info

  const kpis = [
    {
      label: 'ROC-AUC',
      val: (vm?.roc_auc ?? 0.9273).toFixed(3),
      sub: 'Discrimination ability',
      badge: 'Held-out val',
    },
    {
      label: 'PR-AUC',
      val: (vm?.pr_auc ?? 0.6433).toFixed(3),
      sub: 'Precision-recall curve',
      badge: 'Imbalance metric',
    },
    {
      label: 'Precision (τ = 0.80)',
      val: `${((cand?.precision ?? 0.6954) * 100).toFixed(1)}%`,
      sub: 'TP / (TP + FP)',
      badge: 'Low false alarms',
    },
    {
      label: 'Recall (τ = 0.80)',
      val: `${((cand?.recall ?? 0.5524) * 100).toFixed(1)}%`,
      sub: 'TP / (TP + FN)',
      badge: 'Fraud catch rate',
    },
    {
      label: 'Validation Sample',
      val: (s.validation_sample_size ?? 30000).toLocaleString(),
      sub: 'val_sample_30k.parquet',
      badge: 'Offline ground truth',
    },
    {
      label: 'Candidate Threshold',
      val: (cand?.threshold ?? 0.8).toFixed(2),
      sub: 'Balanced operating point',
      badge: 'Prototype only',
    },
  ]

  // Prepare sweep data for chart (precision, recall, F1 in percentages)
  const sweepData = (s.threshold_sweep ?? []).map(p => ({
    threshold: p.threshold,
    Precision: +(p.precision * 100).toFixed(1),
    Recall: +(p.recall * 100).toFixed(1),
    'F1-Score': +(p.f1_score * 100).toFixed(1),
  }))

  // Top gain features formatted for horizontal bar chart
  const featureData = (s.top_features_by_gain ?? []).map(f => ({
    name: f.feature,
    gainPct: +f.gain_percentage.toFixed(2),
    type: f.feature_type,
  }))

  return (
    <div className="space-y-6">
      <PageHead
        title="Model Intelligence Dashboard"
        sub="Offline validation benchmarks, sensitivity trade-offs, and LightGBM model telemetry."
        right={
          <div className="flex items-center gap-2">
            <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-xs font-medium text-amber-300">
              Prototype (Candidate τ = 0.80)
            </span>
            <SourceBadge source={data.source} />
          </div>
        }
      />

      {/* Benchmark Transparency Disclaimer */}
      <div className="rounded-xl border border-line bg-raise/50 p-4 text-xs text-mute flex items-start gap-3">
        <Info className="h-4 w-4 text-cyan2 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold text-white">Offline Held-Out Validation Benchmark: </span>
          All performance metrics represent evaluation on{' '}
          <span className="text-white font-mono">val_sample_30k.parquet</span> (30,000 held-out transactions, 1,050 actual frauds)
          using the candidate decision threshold of 0.80. This system does not track or fabricate live production transactions.
        </div>
      </div>

      {/* Top 6 KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
        {kpis.map(k => (
          <div key={k.label} className="card flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between">
                <p className="text-xs text-mute">{k.label}</p>
              </div>
              <p className="mt-2 font-display text-2xl font-semibold text-white">{k.val}</p>
            </div>
            <div className="mt-3 border-t border-line/60 pt-2 flex items-center justify-between text-[11px] text-mute">
              <span>{k.sub}</span>
            </div>
          </div>
        ))}
      </div>

      {/* Middle Row: Confusion Matrix & Model Architecture */}
      <div className="grid gap-4 lg:grid-cols-2">
        {/* Confusion Matrix Card */}
        <div className="card flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Validation Confusion Matrix</h3>
              <span className="text-xs text-mute">Candidate τ = 0.80</span>
            </div>
            <p className="mt-1 text-xs text-mute">
              Held-out performance on 30,000 ground truth transactions (1,050 Fraud, 28,950 Genuine).
            </p>

            <div className="mt-4 grid grid-cols-2 gap-3 text-center">
              <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-4">
                <p className="text-xs font-medium text-emerald-400">True Negatives (TN)</p>
                <p className="mt-1 font-display text-2xl font-bold text-white">
                  {cm.true_negatives.toLocaleString()}
                </p>
                <p className="mt-1 text-[11px] text-mute">99.1% legitimate cleared</p>
              </div>

              <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-4">
                <p className="text-xs font-medium text-amber-400">False Positives (FP)</p>
                <p className="mt-1 font-display text-2xl font-bold text-white">
                  {cm.false_positives.toLocaleString()}
                </p>
                <p className="mt-1 text-[11px] text-mute">0.9% false alarms</p>
              </div>

              <div className="rounded-xl border border-red-500/20 bg-red-500/5 p-4">
                <p className="text-xs font-medium text-red-400">False Negatives (FN)</p>
                <p className="mt-1 font-display text-2xl font-bold text-white">
                  {cm.false_negatives.toLocaleString()}
                </p>
                <p className="mt-1 text-[11px] text-mute">Missed fraud cases</p>
              </div>

              <div className="rounded-xl border border-cyan2/20 bg-cyan2/5 p-4">
                <p className="text-xs font-medium text-cyan2">True Positives (TP)</p>
                <p className="mt-1 font-display text-2xl font-bold text-white">
                  {cm.true_positives.toLocaleString()}
                </p>
                <p className="mt-1 text-[11px] text-mute">55.2% frauds intercepted</p>
              </div>
            </div>
          </div>

          <p className="mt-4 text-[11px] text-mute border-t border-line/60 pt-3">
            Note: Threshold 0.80 was selected over default 0.50 because it reduces false positives by 86.5% (from 1,885 down to 254) while maintaining 55.2% fraud detection recall.
          </p>
        </div>

        {/* Model Architecture & Training Telemetry */}
        <div className="card flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Model Architecture & Training Context</h3>
              <span className="rounded bg-raise px-2 py-0.5 font-mono text-[11px] text-cyan2">
                LightGBM v{mi.lightgbm_version}
              </span>
            </div>
            <p className="mt-1 text-xs text-mute">
              Deterministic gradient boosting baseline trained on IEEE-CIS benchmark.
            </p>

            <div className="mt-4 space-y-2.5 text-xs">
              <div className="flex items-center justify-between rounded-lg bg-raise/50 px-3 py-2 border border-line/40">
                <span className="flex items-center gap-2 text-mute">
                  <Cpu className="h-3.5 w-3.5 text-cyan2" /> Model Type
                </span>
                <span className="font-medium text-white">{mi.model_type}</span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-raise/50 px-3 py-2 border border-line/40">
                <span className="flex items-center gap-2 text-mute">
                  <Layers className="h-3.5 w-3.5 text-cyan2" /> Booster Complexity
                </span>
                <span className="font-medium text-white">
                  {mi.tree_count} trees / 432 input features ({mi.numerical_features_count} numeric, {mi.categorical_features_count} categorical)
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-raise/50 px-3 py-2 border border-line/40">
                <span className="flex items-center gap-2 text-mute">
                  <Database className="h-3.5 w-3.5 text-cyan2" /> Training Sample Size
                </span>
                <span className="font-medium text-white">
                  {s.training_sample_size?.toLocaleString() ?? '120,000'} rows (train_sample_120k.parquet)
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-raise/50 px-3 py-2 border border-line/40">
                <span className="flex items-center gap-2 text-mute">
                  <Sliders className="h-3.5 w-3.5 text-cyan2" /> Imbalance Strategy
                </span>
                <span className="font-medium text-white">
                  scale_pos_weight = {typeof mi.scale_pos_weight === 'number' ? mi.scale_pos_weight.toFixed(2) : mi.scale_pos_weight} (~27.58:1)
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-raise/50 px-3 py-2 border border-line/40">
                <span className="flex items-center gap-2 text-mute">
                  <ShieldAlert className="h-3.5 w-3.5 text-amber-400" /> Operational Status
                </span>
                <span className="font-medium text-amber-300">{mi.production_status}</span>
              </div>
            </div>
          </div>

          <p className="mt-4 text-[11px] text-mute border-t border-line/60 pt-3">
            Training time: {mi.training_duration_seconds}s. Preprocessing encodings locked in artifacts.
          </p>
        </div>
      </div>

      {/* Diagnostic Charts Row: Sensitivity Curve & Top Gain Features */}
      <div className="grid gap-4 lg:grid-cols-2">
        {/* Sensitivity Curve */}
        <Panel
          t="Decision Threshold Sensitivity Curve"
          sub="Trade-off between Precision, Recall, and F1 across thresholds (0.10 – 0.90)."
        >
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sweepData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
              <CartesianGrid stroke="#1F2A44" vertical={false} />
              <XAxis dataKey="threshold" {...ax} unit="" />
              <YAxis {...ax} unit="%" domain={[0, 100]} />
              <Tooltip
                contentStyle={{ backgroundColor: '#131A2E', borderColor: '#1F2A44', fontSize: '12px' }}
                formatter={(val: any, name: any) => [`${val}%`, name]}
                labelFormatter={l => `Threshold: ${l}`}
              />
              <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} />
              <ReferenceLine
                x={0.8}
                stroke="#EAB308"
                strokeDasharray="3 3"
                label={{ value: 'Candidate τ=0.80', fill: '#EAB308', fontSize: 10, position: 'top' }}
              />
              <Line type="monotone" dataKey="Precision" stroke="#22D3EE" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="Recall" stroke="#F87171" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="F1-Score" stroke="#60A5FA" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>

        {/* Feature Importance Gain */}
        <Panel
          t="Top 10 Model Features by LightGBM Gain"
          sub="Relative reduction in tree split loss across 327 trees (statistical importance, not causation)."
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={featureData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
              <CartesianGrid stroke="#1F2A44" horizontal={false} />
              <XAxis type="number" {...ax} unit="%" domain={[0, 12]} />
              <YAxis type="category" dataKey="name" {...ax} width={80} />
              <Tooltip
                contentStyle={{ backgroundColor: '#131A2E', borderColor: '#1F2A44', fontSize: '12px' }}
                formatter={(val: any) => [`${val}% of total gain`, 'Gain Contribution']}
              />
              <Bar dataKey="gainPct" radius={[0, 4, 4, 0]}>
                {featureData.map(entry => (
                  <Cell
                    key={entry.name}
                    fill={entry.type === 'categorical' ? '#A78BFA' : '#22D3EE'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Panel>
      </div>

      {/* Feature note */}
      <p className="text-[11px] text-mute -mt-2">
        * Cyan bars indicate numerical features; Purple bars indicate categorical features. Anonymized features (V258, V91) are IEEE-CIS proprietary numerical variables and reflect statistical split gain without causal interpretation.
      </p>

      {/* Quick Action: Bulk Analysis Gateway */}
      <div className="card flex flex-col sm:flex-row items-center justify-between gap-4 border-cyan2/30 bg-gradient-to-r from-raise to-raise/40 p-6">
        <div>
          <h3 className="text-base font-semibold text-white">Ready to Evaluate Transactions?</h3>
          <p className="mt-1 max-w-xl text-xs text-mute">
            Upload transaction batches to run chunked streaming inference with candidate threshold 0.80, generate risk bands, and inspect transaction-level TreeSHAP feature explanations in Analyst Mode.
          </p>
        </div>
        <Link
          to="/bulk"
          className="btn-primary inline-flex shrink-0 items-center gap-2 px-5 py-2.5 text-sm font-semibold shadow-lg shadow-cyan2/10 hover:shadow-cyan2/20"
        >
          Open Bulk Analysis
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </div>
  )
}
