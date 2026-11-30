import { useMemo, useState } from 'react'
import { Search, X } from 'lucide-react'
import { getTransactionHistory } from '../services/api'
import { useAsync } from '../hooks/useAsync'
import { Empty, ErrorBox, PageHead, SourceBadge, Spinner, StatusPill, TxTable, fmtDate, fmtMoney, riskColor } from '../components/ui'
import type { Status, Tx } from '../types'
const PAGE = 10
export default function History() {
  const { data, error, loading, retry } = useAsync(() => getTransactionHistory({}))
  const [q, setQ] = useState(''), [status, setStatus] = useState<Status | 'All'>('All'), [from, setFrom] = useState(''), [to, setTo] = useState(''), [min, setMin] = useState(''), [max, setMax] = useState(''), [page, setPage] = useState(1), [sel, setSel] = useState<Tx | null>(null)
  const rows = useMemo(() => (data?.data ?? []).filter(t =>
    (status === 'All' || t.status === status) && (!q || t.id.toLowerCase().includes(q.toLowerCase())) &&
    (!from || t.timestamp.slice(0, 10) >= from) && (!to || t.timestamp.slice(0, 10) <= to) && (!min || t.amount >= +min) && (!max || t.amount <= +max)), [data, q, status, from, to, min, max])
  const pages = Math.max(1, Math.ceil(rows.length / PAGE)), cur = Math.min(page, pages)
  const set = <T,>(f: (v: T) => void) => (v: T) => { f(v); setPage(1) }
  const reset = () => { setQ(''); setStatus('All'); setFrom(''); setTo(''); setMin(''); setMax(''); setPage(1) }
  if (loading) return <Spinner label="Loading transactions" />
  if (error || !data) return <ErrorBox message={error ?? 'No data'} onRetry={retry} />
  return (<div>
    <PageHead title="Transaction history" sub="Search, filter and inspect every scored transaction." right={<SourceBadge source={data.source} />} />
    <div className="card mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
      <div className="relative lg:col-span-2"><Search className="absolute left-3 top-2.5 h-4 w-4 text-mute" /><input className="input pl-9" placeholder="Search by transaction ID" aria-label="Search" value={q} onChange={e => set(setQ)(e.target.value)} /></div>
      <select className="input" aria-label="Status" value={status} onChange={e => set(setStatus)(e.target.value as Status | 'All')}><option value="All">All transactions</option><option value="Fraud">Fraudulent</option><option value="Genuine">Genuine</option><option value="Pending">Pending</option></select>
      <input type="date" className="input" aria-label="From date" value={from} onChange={e => set(setFrom)(e.target.value)} /><input type="date" className="input" aria-label="To date" value={to} onChange={e => set(setTo)(e.target.value)} />
      <button className="btn-ghost" onClick={reset}>Reset filters</button>
      <input type="number" className="input" placeholder="Min amount" aria-label="Min amount" value={min} onChange={e => set(setMin)(e.target.value)} /><input type="number" className="input" placeholder="Max amount" aria-label="Max amount" value={max} onChange={e => set(setMax)(e.target.value)} />
    </div>
    <div className="card">{rows.length === 0 ? <Empty title="No transactions match" hint="Try widening the date range or clearing a filter." action={<button className="btn-ghost mt-2" onClick={reset}>Reset filters</button>} /> : <>
      <TxTable rows={rows.slice((cur - 1) * PAGE, cur * PAGE)} onRow={setSel} />
      <div className="mt-4 flex items-center justify-between text-sm text-mute"><span>{rows.length} transactions</span><div className="flex items-center gap-2"><button className="btn-ghost" disabled={cur === 1} onClick={() => setPage(cur - 1)}>Previous</button><span>Page {cur} of {pages}</span><button className="btn-ghost" disabled={cur === pages} onClick={() => setPage(cur + 1)}>Next</button></div></div></>}</div>
    {sel && <div className="fixed inset-0 z-50 flex justify-end bg-black/60" onClick={() => setSel(null)}><aside className="h-full w-full max-w-sm overflow-y-auto border-l border-line bg-panel p-6" onClick={e => e.stopPropagation()} role="dialog" aria-label="Transaction detail">
      <div className="mb-6 flex items-center justify-between"><h2 className="text-lg font-semibold">{sel.id}</h2><button aria-label="Close" onClick={() => setSel(null)}><X /></button></div>
      <dl className="space-y-4 text-sm">{[['Status', <StatusPill s={sel.status} />], ['Amount', fmtMoney(sel.amount)], ['Date & time', fmtDate(sel.timestamp)], ['Risk score', <span className={`font-medium ${riskColor(sel.riskScore)}`}>{sel.riskScore} / 100</span>], ['Category', sel.category ?? 'Not provided'], ['Merchant', sel.merchant ?? 'Not provided']].map(([k, v]) => <div key={k as string} className="flex justify-between border-b border-line pb-3"><dt className="text-mute">{k}</dt><dd className="text-white">{v}</dd></div>)}</dl></aside></div>}
  </div>)
}
