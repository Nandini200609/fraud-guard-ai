import { useEffect, useRef } from 'react'
// Animated network backdrop: drifting nodes, faint links, and small "packets" travelling along links.
type N = { x: number; y: number; vx: number; vy: number }
type P = { a: number; b: number; t: number; s: number }
export default function TechBackground() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = ref.current!, ctx = c.getContext('2d')!, still = matchMedia('(prefers-reduced-motion: reduce)').matches
    let w = 0, h = 0, raf = 0, nodes: N[] = [], packets: P[] = []
    const LINK = 150
    const resize = () => {
      const d = Math.min(devicePixelRatio || 1, 2); w = innerWidth; h = innerHeight
      c.width = w * d; c.height = h * d; ctx.setTransform(d, 0, 0, d, 0, 0)
      const n = Math.min(90, Math.floor((w * h) / 16000))
      nodes = Array.from({ length: n }, () => ({ x: Math.random() * w, y: Math.random() * h, vx: (Math.random() - 0.5) * 0.25, vy: (Math.random() - 0.5) * 0.25 }))
    }
    const frame = () => {
      ctx.clearRect(0, 0, w, h)
      for (const n of nodes) { if (!still) { n.x += n.vx; n.y += n.vy } if (n.x < 0 || n.x > w) n.vx *= -1; if (n.y < 0 || n.y > h) n.vy *= -1 }
      const links: [number, number][] = []
      for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[i].x - nodes[j].x, dy = nodes[i].y - nodes[j].y, d = Math.hypot(dx, dy)
        if (d < LINK) { links.push([i, j]); ctx.strokeStyle = `rgba(80,140,255,${0.16 * (1 - d / LINK)})`; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(nodes[i].x, nodes[i].y); ctx.lineTo(nodes[j].x, nodes[j].y); ctx.stroke() }
      }
      ctx.fillStyle = 'rgba(34,211,238,0.55)'
      for (const n of nodes) { ctx.beginPath(); ctx.arc(n.x, n.y, 1.4, 0, 6.283); ctx.fill() }
      if (!still) {
        if (packets.length < 10 && links.length && Math.random() < 0.04) { const [a, b] = links[Math.floor(Math.random() * links.length)]; packets.push({ a, b, t: 0, s: 0.008 + Math.random() * 0.01 }) }
        packets = packets.filter(p => (p.t += p.s) < 1)
        for (const p of packets) { const A = nodes[p.a], B = nodes[p.b], x = A.x + (B.x - A.x) * p.t, y = A.y + (B.y - A.y) * p.t
          ctx.fillStyle = 'rgba(34,211,238,0.9)'; ctx.shadowColor = '#22D3EE'; ctx.shadowBlur = 8; ctx.beginPath(); ctx.arc(x, y, 2, 0, 6.283); ctx.fill(); ctx.shadowBlur = 0 }
      }
      raf = requestAnimationFrame(frame)
    }
    const vis = () => { cancelAnimationFrame(raf); if (!document.hidden) raf = requestAnimationFrame(frame) }
    resize(); frame(); addEventListener('resize', resize); document.addEventListener('visibilitychange', vis)
    return () => { cancelAnimationFrame(raf); removeEventListener('resize', resize); document.removeEventListener('visibilitychange', vis) }
  }, [])
  return <canvas ref={ref} aria-hidden="true" className="pointer-events-none fixed inset-0 -z-10 h-full w-full" />
}
