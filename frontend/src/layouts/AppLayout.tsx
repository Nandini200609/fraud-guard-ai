import { useState } from 'react'
import { NavLink, Outlet, Link } from 'react-router-dom'
import { Activity, BrainCircuit, History, LayoutDashboard, Menu, Upload, X } from 'lucide-react'
import { Logo, ModeIndicator } from '../components/ui'
const nav = [{ to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard }, { to: '/bulk', label: 'Bulk analysis', icon: Upload }, { to: '/history', label: 'Transaction history', icon: History }, { to: '/insights', label: 'Model insights', icon: BrainCircuit }]
export default function AppLayout() {
  const [open, setOpen] = useState(false)
  const links = (
    <nav className="flex flex-col gap-1">{nav.map(n => (
      <NavLink key={n.to} to={n.to} onClick={() => setOpen(false)} className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${isActive ? 'bg-volt/15 text-white' : 'text-mute hover:bg-raise hover:text-white'}`}><n.icon className="h-4 w-4" />{n.label}</NavLink>))}</nav>)
  return (
    <div className="min-h-screen lg:flex">
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-line bg-panel/60 p-5 lg:flex"><Link to="/" className="mb-8"><Logo /></Link>{links}</aside>
      {open && <div className="fixed inset-0 z-40 bg-black/60 lg:hidden" onClick={() => setOpen(false)}><aside className="h-full w-72 bg-panel p-5" onClick={e => e.stopPropagation()}><div className="mb-8 flex justify-between"><Logo /><button aria-label="Close menu" onClick={() => setOpen(false)}><X /></button></div>{links}</aside></div>}
      <div className="min-w-0 flex-1">
        <header className="flex items-center justify-between gap-3 border-b border-line px-5 py-3"><button className="lg:hidden" aria-label="Open menu" onClick={() => setOpen(true)}><Menu /></button><span className="hidden items-center gap-2 text-sm text-mute lg:flex"><Activity className="h-4 w-4 text-cyan2" />Fraud intelligence console</span><ModeIndicator /></header>
        <main className="mx-auto max-w-7xl p-5 lg:p-8"><Outlet /></main>
      </div>
    </div>)
}
