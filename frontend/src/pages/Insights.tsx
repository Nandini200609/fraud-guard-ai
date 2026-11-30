import { getModelMetrics } from '../services/api'
import { useAsync } from '../hooks/useAsync'
import { DemoBadge, ErrorBox, PageHead, Spinner } from '../components/ui'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
const pct = (v: number | null | undefined) => v == null ? '—' : (v * 100).toFixed(1) + '%'
const Wait = ({ t }: { t: string }) => <div className="flex h-52 items-center justify-center rounded-xl border border-dashed border-line px-4 text-center text-sm text-mute">{t} will appear when the backend provides evaluation data.</div>
export default function Insights() {
  const { data, error, loading, retry } = useAsync(getModelMetrics)
  if (loading) return <Spinner label="Loading metrics" />
  if (error || !data) return <ErrorBox message={error ?? 'No data'} onRetry={retry} />
  const m = data.data, ph = data.source === 'demo'
  const curve = (title: string, d: any[] | null, x: string, y: string) => <div className="card"><h3 className="mb-4 text-sm font-semibold">{title}</h3>{d ? <div className="h-52"><ResponsiveContainer><LineChart data={d}><CartesianGrid stroke="#1F2A44" /><XAxis dataKey={x} stroke="#8A96B2" fontSize={11} type="number" domain={[0, 1]} /><YAxis stroke="#8A96B2" fontSize={11} domain={[0, 1]} /><Tooltip /><Line dataKey={y} stroke="#22D3EE" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div> : <Wait t={title} />}</div>
  return (<div>
    <PageHead title="Model insights" sub="How well the fraud model performs on held-out data." right={ph ? <DemoBadge label="Placeholders: no evaluation data yet" /> : undefined} />
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{[['Precision', m.precision], ['Recall', m.recall], ['F1-score', m.f1], ['PR-AUC', m.prAuc]].map(([l, v]) => <div key={l as string} className="card"><p className="text-xs text-mute">{l}</p><p className="mt-2 font-display text-2xl font-semibold text-white">{pct(v as number | null)}</p>{ph && <p className="mt-1 text-xs text-mute">Awaiting backend</p>}</div>)}</div>
    <div className="mt-4 grid gap-4 lg:grid-cols-3">
      <div className="card"><h3 className="mb-4 text-sm font-semibold">Confusion matrix</h3>{m.confusion ? <div className="grid grid-cols-2 gap-2 text-center">{m.confusion.flat().map((n, i) => <div key={i} className="rounded-lg bg-volt/15 py-8 font-display text-xl text-white">{n.toLocaleString()}</div>)}</div> : <Wait t="The confusion matrix" />}</div>
      {curve('ROC curve', m.rocCurve, 'fpr', 'tpr')}{curve('Precision-recall curve', m.prCurve, 'recall', 'precision')}
    </div>
    <div className="card mt-4"><h3 className="mb-4 text-sm font-semibold">Model comparison</h3>
      {m.comparison ? <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead className="text-xs text-mute"><tr>{['Model', 'Precision', 'Recall', 'F1', 'PR-AUC'].map(h => <th key={h} className="py-2 font-medium">{h}</th>)}</tr></thead><tbody>{m.comparison.map(c => <tr key={c.model} className="border-t border-line"><td className="py-3 text-white">{c.model}</td><td>{pct(c.precision)}</td><td>{pct(c.recall)}</td><td>{pct(c.f1)}</td><td>{pct(c.prAuc)}</td></tr>)}</tbody></table></div> : <Wait t="The model comparison" />}</div>
  </div>)
}
