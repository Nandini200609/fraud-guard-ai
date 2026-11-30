import React from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, MemoryRouter } from 'react-router-dom'
import App from './App'
import './index.css'
// Hosted previews can't use path routing, so VITE_ROUTER=memory switches to in-memory navigation.
const Router = import.meta.env.VITE_ROUTER === 'memory' ? MemoryRouter : BrowserRouter
createRoot(document.getElementById('root')!).render(<React.StrictMode><Router><App /></Router></React.StrictMode>)
