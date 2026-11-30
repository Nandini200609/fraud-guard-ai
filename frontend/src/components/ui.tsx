import { AlertTriangle, FlaskConical, Inbox, Loader2, ShieldCheck } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Status, Tx } from '../types'
import { isDemoMode } from '../services/api'

export const Logo = ({ className = '' }: { className?: string }) => (
  <span className={`inline-flex items-center gap-2 font-display font-semibold text-white ${className}`}><ShieldCheck className="h-6 w-6 text-cyan2" />FraudGuard AI</span>)
export const DemoBadge = ({ label = 'Demo data' }: { label?: string }) => (
  <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/30 bg-amber-400/10 px-2.5 py-1 text-xs font-medium text-amber-300"><FlaskConical className="h-3.5 w-3.5" />{label}</span>)
export const SourceBadge = ({ source }: { source: 'demo' | 'api' }) => source === 'demo' ? <DemoBadge /> : <span className="rounded-full border border-emerald-400/30 bg-emerald-400/10 px-2.5 py-1 text-xs text-emerald-300">Live data</span>
export const ModeIndicator = () => isDemoMode ? <DemoBadge label="Demo mode: backend not connected" /> : <span className="rounded-full border border-emerald-400/30 bg-emerald-400/10 px-2.5 py-1 text-xs text-emerald-300">Connected to API</span>
export const PageHead = ({ title, sub, right }: { title: string; sub: string; right?: ReactNode }) => (
  <div className="mb-6 flex flex-wrap items-end justify-between gap-3"><div><h1 className="text-2xl font-semibold">{title}</h1><p className="mt-1 max-w-xl text-sm text-mute">{sub}</p></div>{right}</div>)
export const Spinner = ({ label = 'Loading' }: { label?: string }) => <div className="flex items-center justify-center gap-2 py-10 text-sm text-mute" role="status"><Loader2 className="h-4 w-4 animate-spin" />{label}…</div>
export const ErrorBox = ({ message, onRetry }: { message: string; onRetry?: () => void }) => (
  <div className="card flex items-start gap-3 border-red-500/30"><AlertTriangle className="mt-0.5 h-5 w-5 text-red-400" /><div className="flex-1 text-sm"><p className="font-medium text-white">Could not load data</p><p className="text-mute">{message}</p></div>{onRetry && <button className="btn-ghost" onClick={onRetry}>Try again</button>}</div>)
export const Empty = ({ title, hint, action }: { title: string; hint: string; action?: ReactNode }) => (
  <div className="flex flex-col items-center gap-2 py-12 text-center"><Inbox className="h-8 w-8 text-mute" /><p className="font-medium text-white">{title}</p><p className="max-w-xs text-sm text-mute">{hint}</p>{action}</div>)
const pill: Record<Status, string> = { Fraud: 'bg-red-500/15 text-red-300', Genuine: 'bg-emerald-500/15 text-emerald-300', Pending: 'bg-amber-500/15 text-amber-300' }
export const StatusPill = ({ s }: { s: Status }) => <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${pill[s]}`}>{s}</span>
export const riskColor = (n: number) => n >= 70 ? 'text-red-300' : n >= 35 ? 'text-amber-300' : 'text-emerald-300'
export const fmtMoney = (n: number) => n.toLocaleString('en-US', { style: 'currency', currency: 'USD' })
export const fmtDate = (s: string) => new Date(s).toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })
export const ChartTip = ({ active, payload, label }: any) => active && payload?.length ? (
  <div className="rounded-lg border border-line bg-raise px-3 py-2 text-xs"><p className="mb-1 text-mute">{label}</p>{payload.map((p: any) => <p key={p.name} style={{ color: p.color || p.payload?.fill }}>{p.name}: {p.value}</p>)}</div>) : null
export function TxTable({ rows, onRow }: { rows: Tx[]; onRow?: (t: Tx) => void }) {
  return (<div className="overflow-x-auto"><table className="w-full min-w-[560px] text-left text-sm"><thead className="text-xs text-mute"><tr className="border-b border-line">{['Transaction ID', 'Amount', 'Date & time', 'Risk score', 'Status'].map(h => <th key={h} className="py-2 pr-4 font-medium">{h}</th>)}</tr></thead>
    <tbody>{rows.map(t => (<tr key={t.id} onClick={() => onRow?.(t)} className={`border-b border-line/60 ${onRow ? 'cursor-pointer hover:bg-raise/60' : ''}`}>
      <td className="py-3 pr-4 font-medium text-white">{t.id}</td><td className="pr-4">{fmtMoney(t.amount)}</td><td className="pr-4 text-mute">{fmtDate(t.timestamp)}</td><td className={`pr-4 font-medium ${riskColor(t.riskScore)}`}>{t.riskScore}</td><td><StatusPill s={t.status} /></td></tr>))}</tbody></table></div>)
}
