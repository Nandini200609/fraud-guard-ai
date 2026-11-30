import { Link } from 'react-router-dom'
import { Gauge, LineChart, Radar, ScanSearch, Zap } from 'lucide-react'
import { Logo, DemoBadge } from '../components/ui'
const features = [
  { icon: Zap, t: 'Real-time fraud detection', d: 'Score each payment in the moment it happens, before funds move.' },
  { icon: Gauge, t: 'Intelligent risk scoring', d: 'A 0–100 score with the signals that drove it, so reviewers can act fast.' },
  { icon: Radar, t: 'Transaction monitoring', d: 'Watch live activity and search every past transaction in one place.' },
  { icon: LineChart, t: 'Data-driven fraud analytics', d: 'Track fraud rates and model quality over time, not just alerts.' },
]
const feed = [{ id: 'TXN-902114', a: '$48.20', s: 6 }, { id: 'TXN-902107', a: '$1,920.00', s: 91 }, { id: 'TXN-902100', a: '$212.75', s: 38 }, { id: 'TXN-902093', a: '$12.40', s: 4 }]
export default function Landing() {
  return (
    <div>
      <header className="mx-auto flex max-w-7xl items-center justify-between px-5 py-5">
        <Logo />
        <nav className="flex items-center gap-2 text-sm"><a href="#features" className="hidden px-3 text-mute hover:text-white sm:block">Features</a><Link to="/dashboard" className="btn-ghost">Dashboard</Link><Link to="/bulk" className="btn-primary">Analyze</Link></nav>
      </header>
      <section className="mx-auto grid max-w-7xl items-center gap-12 px-5 pb-20 pt-14 lg:grid-cols-[1.1fr_1fr]">
        <div>
          <h1 className="text-4xl font-bold leading-[1.08] sm:text-6xl">Detect Fraud Before It Happens.</h1>
          <p className="mt-5 max-w-lg text-lg text-mute">FraudGuard AI uses machine learning to score card transactions for fraud risk, so your team can stop suspicious payments and approve genuine ones with confidence.</p>
          <div className="mt-8 flex flex-wrap gap-3"><Link to="/dashboard" className="btn-primary px-5 py-3">Explore Dashboard</Link><Link to="/bulk" className="btn-ghost px-5 py-3">Bulk Analysis</Link></div>
        </div>
        <div className="card relative p-0">
          <div className="flex items-center justify-between border-b border-line px-5 py-3"><span className="text-sm font-medium text-white">Live scoring queue</span><DemoBadge label="Sample, not live" /></div>
          <ul>{feed.map((f, i) => (
            <li key={f.id} className="flex items-center gap-4 border-b border-line/60 px-5 py-4 last:border-0">
              <div className="flex-1"><p className="text-sm font-medium text-white">{f.id}</p><p className="text-xs text-mute">{f.a}</p></div>
              <div className="h-1.5 w-28 overflow-hidden rounded-full bg-ink"><div className={`h-full rounded-full ${f.s >= 70 ? 'bg-red-400' : f.s >= 35 ? 'bg-amber-400' : 'bg-cyan2'}`} style={{ width: `${f.s}%`, transition: `width .9s ${i * 0.15}s ease-out` }} /></div>
              <span className={`w-14 text-right text-sm font-medium ${f.s >= 70 ? 'text-red-300' : 'text-white'}`}>{f.s >= 70 ? 'Blocked' : 'Cleared'}</span>
            </li>))}</ul>
        </div>
      </section>
      <section id="features" className="mx-auto max-w-7xl px-5 pb-24">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{features.map(f => (<div key={f.t} className="card"><f.icon className="mb-4 h-5 w-5 text-cyan2" /><h3 className="font-semibold">{f.t}</h3><p className="mt-2 text-sm text-mute">{f.d}</p></div>))}</div>
        <div className="mt-10 flex justify-center"><Link to="/bulk" className="btn-ghost"><ScanSearch className="h-4 w-4" />Upload a CSV for bulk analysis</Link></div>
      </section>
    </div>)
}
