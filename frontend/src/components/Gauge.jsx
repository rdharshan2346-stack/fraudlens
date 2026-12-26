import { useEffect, useId, useRef, useState } from 'react'

const ARC = 'M 20 115 A 90 90 0 0 1 200 115'

// Animates from the value currently shown to the target.
function useTween(target, duration = 900) {
  const [value, setValue] = useState(0)
  const shown = useRef(0)
  useEffect(() => {
    // No score: empty the gauge at once, so an old arc never sits above a dash.
    if (target === null) {
      shown.current = 0
      setValue(0)
      return
    }
    const from = shown.current
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let frame
    let start
    const tick = (now) => {
      start ??= now
      const t = still ? 1 : Math.min((now - start) / duration, 1)
      shown.current = from + (target - from) * (1 - (1 - t) ** 3)
      setValue(shown.current)
      if (t < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [target, duration])
  return value
}

export default function Gauge({ score, label, loading, ticks = [30, 70], name }) {
  const value = useTween(score)
  // two gauges are on screen at once, so each needs its own gradient
  const gold = useId()
  const high = label === 'high'
  const hasScore = score !== null && !loading

  return (
    <svg
      viewBox="0 0 220 158"
      className="mx-auto w-full max-w-xs"
      role="img"
      aria-label={`${name ? `${name}: ` : ''}${loading ? 'Checking the transaction' : hasScore ? `Risk score ${score} out of 100, ${label} risk` : 'No risk score yet'}`}
    >
      <defs>
        <linearGradient id={gold} x1="0" x2="1">
          <stop offset="0" stopColor="#8a6d17" />
          <stop offset="1" stopColor="#f0d77f" />
        </linearGradient>
      </defs>
      <path d={ARC} fill="none" stroke="#2c2c30" strokeWidth="12" strokeLinecap="round" />
      {loading && (
        <path d={ARC} fill="none" stroke={`url(#${gold})`} strokeWidth="12" strokeLinecap="round" pathLength="100" strokeDasharray="25 100" className="sweep" />
      )}
      {!loading && value > 0.5 && (
        <path d={ARC} fill="none" stroke={high ? 'var(--color-risk)' : `url(#${gold})`} strokeWidth="12" strokeLinecap="round" pathLength="100" strokeDasharray={`${value} 100`} />
      )}
      {/* tick marks at the label boundaries */}
      {ticks.map((at) => (
        <line key={at} x1="12" y1="115" x2="28" y2="115" stroke="#0a0a0b" strokeWidth="2" transform={`rotate(${at * 1.8} 110 115)`} />
      ))}
      {hasScore && (
        <line x1="40" y1="115" x2="27" y2="115" stroke="#e8ca6a" strokeWidth="3" strokeLinecap="round" transform={`rotate(${value * 1.8} 110 115)`} />
      )}
      <text x="110" y="96" textAnchor="middle" className="fill-ash-100 font-serif text-[52px] font-semibold lining-nums tabular-nums">
        {hasScore ? Math.round(value) : '—'}
      </text>
      <text x="110" y="120" textAnchor="middle" className="fill-ash-400 text-[9px] font-semibold tracking-[0.25em] uppercase">
        Risk score
      </text>
      <text x="20" y="138" textAnchor="middle" className="fill-ash-400 text-[9px]">0</text>
      <text x="200" y="138" textAnchor="middle" className="fill-ash-400 text-[9px]">100</text>
    </svg>
  )
}
