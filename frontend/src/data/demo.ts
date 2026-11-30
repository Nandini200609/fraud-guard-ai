// DEMO DATA ONLY. Nothing here comes from a trained model. Used when VITE_API_BASE_URL is empty.
import type { Tx, DashboardStats, AnalysisResult, BulkResult } from '../types'
function rng(seed: number) { return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } }
const cats = ['Groceries', 'Electronics', 'Travel', 'Fuel', 'Dining', 'Online services', 'Jewelry']
const merchants = ['Northwind Mart', 'Volta Electronics', 'SkyLine Air', 'PetroOne', 'Cafe Lumen', 'StreamBox', 'Aurum & Co']
export const demoTransactions: Tx[] = (() => {
  const r = rng(42), out: Tx[] = [], now = new Date('2026-11-20T10:00:00Z').getTime()
  for (let i = 0; i < 137; i++) {
    const fraudish = r() < 0.12, risk = Math.round(fraudish ? 62 + r() * 37 : r() * 55), c = Math.floor(r() * cats.length)
    out.push({ id: `TXN-${902114 - i * 7}`, amount: Math.round((fraudish ? 300 + r() * 2400 : 4 + r() * 420) * 100) / 100, timestamp: new Date(now - i * 47 * 60000 - r() * 1e6).toISOString(), riskScore: risk, status: i < 3 ? 'Pending' : risk >= 70 ? 'Fraud' : 'Genuine', category: cats[c], merchant: merchants[c] })
  }
  return out
})()
export const demoStats = (): DashboardStats => {
  const f = demoTransactions.filter(t => t.status === 'Fraud').length, g = demoTransactions.filter(t => t.status === 'Genuine').length, r = rng(7)
  return { total: demoTransactions.length, fraud: f, genuine: g, rate: 94.2, avgRisk: Math.round(demoTransactions.reduce((s, t) => s + t.riskScore, 0) / demoTransactions.length),
    trend: Array.from({ length: 14 }, (_, i) => ({ d: `Nov ${i + 6}`, genuine: Math.round(60 + r() * 40), fraud: Math.round(3 + r() * 10) })), recent: demoTransactions.slice(0, 8) }
}
export const demoAnalysis = (amount: number): AnalysisResult => {
  const p = Math.min(0.97, Math.max(0.03, amount / 3000)), s = Math.round(p * 100)
  return { probability: p, riskScore: s, prediction: s >= 50 ? 'Fraudulent' : 'Genuine', category: s >= 70 ? 'High' : s >= 35 ? 'Medium' : 'Low',
    indicators: [{ label: 'Amount relative to typical spend', impact: s > 50 ? 'high' : 'low', detail: 'Sample indicator' }, { label: 'Billing / shipping distance', impact: 'medium', detail: 'Sample indicator' }] }
}
export const demoBulk = (rows: number): BulkResult => {
  const r = rng(rows), list = Array.from({ length: rows }, (_, i) => { const s = Math.round(r() * (r() < 0.1 ? 100 : 55)); return { row: i + 1, riskScore: s, status: (s >= 70 ? 'Fraud' : 'Genuine') as 'Fraud' | 'Genuine' } })
  const fraud = list.filter(x => x.status === 'Fraud').length
  return { total: rows, fraud, genuine: rows - fraud, rows: list }
}
