import { useRef, useState } from 'react'
import { ChevronDown, ChevronUp, Download, FileText, UploadCloud, X } from 'lucide-react'
import { uploadTransactionsCSV } from '../services/api'
import type { BulkResult } from '../types'
import { DemoBadge, ErrorBox, PageHead } from '../components/ui'

export default function Bulk() {
  const input = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null), [rows, setRows] = useState(0), [drag, setDrag] = useState(false), [prog, setProg] = useState(0)
  const [busy, setBusy] = useState(false), [res, setRes] = useState<{ r: BulkResult; demo: boolean } | null>(null), [err, setErr] = useState<string | null>(null)
  const [explain, setExplain] = useState(false)
  const [expandedRows, setExpandedRows] = useState<Record<number, boolean>>({})

  async function pick(f?: File) {
    if (!f) return; setRes(null); setErr(null); setExpandedRows({})
    if (!f.name.toLowerCase().endsWith('.csv')) {
      setFile(null)
      if (input.current) input.current.value = ''
      return setErr('Choose a .csv file. Other formats are not supported.')
    }
    try {
      const text = await f.text(); const n = Math.max(0, text.split(/\r?\n/).filter(l => l.trim()).length - 1)
      if (!n) {
        setFile(null)
        if (input.current) input.current.value = ''
        return setErr('This file has no data rows. Add a header row and at least one transaction.')
      }
      setFile(f); setRows(n); setProg(0)
    } catch (readErr) {
      setFile(null)
      if (input.current) input.current.value = ''
      setErr(`Failed to read file: ${(readErr as Error).message}`)
    }
  }

  async function analyze() {
    if (!file || busy) return; setBusy(true); setErr(null); setProg(0); setExpandedRows({})
    const t = setInterval(() => setProg(p => Math.min(90, p + 10)), 150)
    try {
      const o = await uploadTransactionsCSV(file, rows, {
        includeExplanations: explain,
        topNFeatures: 3,
      })
      setProg(100)
      setRes({ r: o.data, demo: o.source === 'demo' })
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      clearInterval(t)
      setBusy(false)
    }
  }

  function download() {
    if (!res) return
    const blob = res.r.blob || (res.r.rows ? new Blob(['row,risk_score,status\n' + res.r.rows.map(x => `${x.row},${x.riskScore},${x.status}`).join('\n')], { type: 'text/csv' }) : null)
    if (!blob) return
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = res.r.filename || `fraudguard-results${res.demo ? '-DEMO' : ''}.csv`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  return (<div>
    <PageHead title="Bulk analysis" sub="Upload a CSV of transactions and score every row at once." />
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="card">
        <div role="button" tabIndex={0} onClick={() => !busy && input.current?.click()} onKeyDown={e => !busy && e.key === 'Enter' && input.current?.click()}
          onDragOver={e => { e.preventDefault(); if (!busy) setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); if (!busy) pick(e.dataTransfer.files[0]) }}
          className={`flex cursor-pointer flex-col items-center gap-2 rounded-xl border-2 border-dashed px-6 py-12 text-center transition ${busy ? 'opacity-50 cursor-not-allowed border-line' : drag ? 'border-cyan2 bg-cyan2/5' : 'border-line hover:border-volt'}`}>
          <UploadCloud className="h-8 w-8 text-cyan2" /><p className="font-medium text-white">Drop a CSV here, or select a file</p><p className="text-sm text-mute">First row must be column headers.</p>
          <input ref={input} type="file" accept=".csv,text/csv" hidden disabled={busy} onChange={e => pick(e.target.files?.[0])} />
        </div>
        {file && <div className="mt-4 flex items-center gap-3 rounded-lg bg-ink p-3 text-sm"><FileText className="h-5 w-5 text-mute" /><div className="min-w-0 flex-1"><p className="truncate text-white">{file.name}</p><p className="text-xs text-mute">{(file.size / 1024).toFixed(1)} KB · {rows} rows</p></div><button aria-label="Remove file" disabled={busy} className="text-mute hover:text-white disabled:opacity-50" onClick={() => { setFile(null); setRes(null); setErr(null); setProg(0); setExpandedRows({}); if (input.current) input.current.value = '' }}><X className="h-4 w-4" /></button></div>}

        <div className="mt-4 flex items-center justify-between rounded-lg bg-ink p-3 text-sm">
          <label htmlFor="shap-toggle" className="flex cursor-pointer items-center gap-2 text-mute hover:text-white">
            <input
              id="shap-toggle"
              type="checkbox"
              checked={explain}
              disabled={busy}
              onChange={e => setExplain(e.target.checked)}
              className="h-4 w-4 rounded border-line bg-ink text-volt focus:ring-volt"
            />
            <span className="font-medium text-white">Generate TreeSHAP explanations (Analyst Mode)</span>
          </label>
        </div>

        {(busy || prog > 0) && <div className="mt-4" role="progressbar" aria-valuenow={prog}><div className="h-2 overflow-hidden rounded-full bg-ink"><div className="h-full bg-volt transition-all" style={{ width: `${prog}%` }} /></div><p className="mt-1 text-xs text-mute">{prog}%</p></div>}
        <button className="btn-primary mt-4 w-full" disabled={!file || busy} onClick={analyze}>{busy ? 'Analyzing…' : 'Analyze file'}</button>
        {err && <div className="mt-4"><ErrorBox message={err} /></div>}
      </div>

      <div className="card"><h3 className="mb-4 text-sm font-semibold">Results</h3>
        {!res ? <p className="py-12 text-center text-sm text-mute">Results appear here after you analyze a file.</p> : (<div className="space-y-4">
          {res.demo ? (
            <DemoBadge label="Demo mode: sample output, not model predictions" />
          ) : (
            <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-400">
              Scoring complete: {res.r.total} transactions processed via LightGBM baseline (threshold 0.80){res.r.hasExplanations ? ' with TreeSHAP explanations' : ''}.
            </div>
          )}
          <div className="grid grid-cols-3 gap-3 text-center">{[['Rows', res.r.total, 'text-white'], ['Fraudulent', res.r.fraud, 'text-red-300'], ['Genuine', res.r.genuine, 'text-emerald-300']].map(([l, v, c]) => <div key={l as string} className="rounded-lg bg-ink p-4"><p className="text-xs text-mute">{l}</p><p className={`font-display text-2xl font-semibold ${c}`}>{v}</p></div>)}</div>

          {res.r.hasExplanations && res.r.previewRows && res.r.previewRows.length > 0 && (
            <div className="mt-4 space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-mute">
                  Transaction Explanations Preview (First {res.r.previewRows.length} of {res.r.total})
                </h4>
              </div>

              <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
                {res.r.previewRows.map(tx => {
                  const isExpanded = !!expandedRows[tx.rowNumber]
                  return (
                    <div
                      key={tx.rowNumber}
                      className="rounded-lg border border-line bg-ink/70 p-3 text-xs transition hover:border-slate-600"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-medium text-white">
                            {tx.transactionId ? `#${tx.transactionId}` : `Row ${tx.rowNumber}`}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                              tx.isFraud ? 'bg-red-500/20 text-red-300' : 'bg-emerald-500/20 text-emerald-300'
                            }`}
                          >
                            {tx.isFraud ? 'Fraud' : 'Genuine'}
                          </span>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-mute">
                            {tx.riskLevel}
                          </span>
                        </div>
                        <div className="flex items-center gap-3">
                          <span className="font-mono text-mute">
                            P(Fraud): <span className="text-white">{(tx.probability * 100).toFixed(2)}%</span>
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedRows(prev => ({ ...prev, [tx.rowNumber]: !prev[tx.rowNumber] }))
                            }
                            className="inline-flex items-center gap-1 text-[11px] font-medium text-volt hover:underline"
                          >
                            {tx.isFraud ? 'Why flagged?' : 'Why marked genuine?'}
                            {isExpanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                          </button>
                        </div>
                      </div>

                      {isExpanded && (
                        <div className="mt-3 border-t border-line/60 pt-2 space-y-2">
                          {tx.topFraudFactors.length > 0 && (
                            <div>
                              <p className="font-semibold text-red-300 mb-1">
                                ▲ Pushing toward Fraud (+ log-odds impact):
                              </p>
                              <div className="flex flex-wrap gap-1.5">
                                {tx.topFraudFactors.map((f, idx) => (
                                  <span
                                    key={idx}
                                    className="rounded border border-red-500/30 bg-red-500/10 px-2 py-0.5 font-mono text-[11px] text-red-200"
                                  >
                                    {f}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {tx.topGenuineFactors.length > 0 && (
                            <div>
                              <p className="font-semibold text-emerald-300 mb-1">
                                ▼ Pushing toward Genuine (- log-odds impact):
                              </p>
                              <div className="flex flex-wrap gap-1.5">
                                {tx.topGenuineFactors.map((f, idx) => (
                                  <span
                                    key={idx}
                                    className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-200"
                                  >
                                    {f}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {tx.baseValue !== undefined && (
                            <div className="text-[10px] text-mute pt-1">
                              Model Base Value (prior log-odds): <span className="font-mono text-slate-400">{tx.baseValue}</span>
                            </div>
                          )}

                          <p className="text-[10px] italic text-mute/80 pt-1">
                            * Note: TreeSHAP contributions represent model impact in log-odds space, not direct percentage changes or proof of fraud. Exact model feature names are displayed.
                          </p>
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          <button className="btn-ghost w-full" onClick={download}><Download className="h-4 w-4" />Download results (CSV)</button></div>)}
      </div>
    </div></div>)
}

