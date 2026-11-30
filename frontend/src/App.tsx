import { Routes, Route, Navigate, useLocation } from 'react-router-dom'
import AppLayout from './layouts/AppLayout'
import Landing from './pages/Landing'
import Dashboard from './pages/Dashboard'
import Bulk from './pages/Bulk'
import History from './pages/History'
import Insights from './pages/Insights'
import TechBackground from './components/TechBackground'
export default function App() {
  const { pathname } = useLocation()
  return (<>
    <TechBackground />
    <div key={pathname} className="page-in">
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route element={<AppLayout />}>
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/analyze" element={<Navigate to="/bulk" replace />} />
          <Route path="/bulk" element={<Bulk />} />
          <Route path="/history" element={<History />} />
          <Route path="/insights" element={<Insights />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  </>)
}
