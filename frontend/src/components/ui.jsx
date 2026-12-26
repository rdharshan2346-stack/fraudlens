import { useCallback, useEffect, useState } from 'react'
import { explain } from '../reasons.js'

export const WITH_BALANCES = 'Uses balances'
export const WITHOUT_BALANCES = 'No balances'

export function ModelTag({ children }) {
  return (
    <span className="inline-block rounded-full border border-gold-deep px-3 py-1 text-[11px] font-bold tracking-widest text-gold-light uppercase">
      {children}
    </span>
  )
}

export function RiskLabel({ label }) {
  const style = {
    high: 'border-risk text-risk',
    medium: 'border-gold text-gold-light',
    low: 'border-ash-600 text-ash-100',
  }[label]
  return (
    <span className={`inline-block rounded-full border px-4 py-1 text-xs font-bold tracking-[0.18em] whitespace-nowrap uppercase ${style}`}>
      {label} risk
    </span>
  )
}

export function Reasons({ result, txn }) {
  return (
    <ol className="space-y-3">
      {result.top_features.slice(0, 3).map((item, i) => {
        const reason = explain(item, txn)
        return (
          <li key={item.feature} className="flex gap-3">
            <span className="flex size-7 shrink-0 items-center justify-center rounded-full border border-gold-deep font-serif text-gold-light">
              {i + 1}
            </span>
            <p className="text-sm leading-relaxed">
              {reason.text}{' '}
              <span className="whitespace-nowrap text-ash-400">
                <span aria-hidden="true">{reason.up ? '▲ ' : '▼ '}</span>
                {reason.effect}
              </span>
            </p>
          </li>
        )
      })}
    </ol>
  )
}

export function ErrorState({ message, onRetry }) {
  return (
    <div role="alert" className="rounded-xl border border-gold-deep bg-ash-800 p-5 text-center">
      <h3 className="text-xl text-gold-light">Something went wrong</h3>
      <p className="mt-1 text-sm text-ash-400">{message}</p>
      <button type="button" className="btn-quiet mt-4" onClick={onRetry}>
        Try again
      </button>
    </div>
  )
}

export function Loading({ children }) {
  return (
    <div role="status" className="panel flex items-center justify-center gap-3 text-sm text-ash-400">
      <span className="size-4 animate-spin rounded-full border-2 border-ash-700 border-t-gold" />
      {children}
    </div>
  )
}

export function PageTitle({ eyebrow, title, children }) {
  return (
    <header className="mb-6 sm:mb-8">
      <p className="eyebrow">{eyebrow}</p>
      <h1 className="mt-1 text-3xl sm:text-4xl">{title}</h1>
      {children && <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ash-400">{children}</p>}
    </header>
  )
}

// Runs one data call and tracks loading, data and error.
export function useData(load) {
  const [state, setState] = useState({ loading: true })
  const run = useCallback(() => {
    setState({ loading: true })
    load().then(
      (data) => setState({ data }),
      (error) => setState({ error: error.message }),
    )
  }, [load])
  useEffect(() => {
    run()
  }, [run])
  return { ...state, retry: run }
}
