import { useCallback, useEffect, useState } from 'react'
import { clearHistory, getHistory, isDemo } from '../api.js'
import { ErrorState, Loading, PageTitle, Reasons, RiskLabel, useData, WITH_BALANCES, WITHOUT_BALANCES } from '../components/ui.jsx'
import { money, riskScore, typeLabel } from '../format.js'

function Score({ tag, value, label }) {
  return (
    <span className="rounded-lg border border-ash-700 px-3 py-2">
      <span className="block text-[10px] font-bold tracking-widest text-ash-400 uppercase">{tag}</span>
      {value === null ? (
        <span className="mt-1 block text-sm text-ash-400">Not scored</span>
      ) : (
        <span className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className={`font-serif text-3xl lining-nums tabular-nums ${label === 'high' ? 'text-risk' : 'text-gold-light'}`}>
            {riskScore(value)}
          </span>
          <RiskLabel label={label} />
        </span>
      )}
    </span>
  )
}

function Entry({ item }) {
  const { transaction: txn, no_balances: other } = item
  return (
    <li className="panel !p-0">
      <details className="group">
        <summary className="grid cursor-pointer list-none gap-3 p-4 sm:p-5 lg:grid-cols-[1fr_auto] lg:items-center">
          <span className="min-w-0">
            <span className="block font-semibold">
              <span className="capitalize">{typeLabel(txn.type)}</span> · <span className="tabular-nums">{money(txn.amount)}</span>
            </span>
            <span className="block text-xs break-all text-ash-400">
              {txn.nameOrig} → {txn.nameDest}
            </span>
            <span className="block text-xs text-ash-400">
              {new Date(item.created_at).toLocaleString()} <span className="text-gold group-open:hidden">· Show reasons</span>
              <span className="hidden text-gold group-open:inline">· Hide reasons</span>
            </span>
          </span>
          <span className="grid grid-cols-2 gap-2 sm:w-96">
            <Score tag={WITH_BALANCES} value={item.fraud_probability} label={item.risk_label} />
            <Score tag={WITHOUT_BALANCES} value={other ? other.risk_score : null} label={other?.risk_label} />
          </span>
        </summary>
        <div className="grid gap-6 border-t border-ash-700 p-4 sm:p-5 lg:grid-cols-2">
          <div>
            <h3 className="mb-3 text-lg text-gold-light">{WITH_BALANCES}</h3>
            <Reasons result={item} txn={txn} />
          </div>
          <div>
            <h3 className="mb-3 text-lg text-gold-light">{WITHOUT_BALANCES}</h3>
            {other ? (
              <Reasons result={other} txn={txn} />
            ) : (
              <p className="text-sm text-ash-400">This check was not scored by the no-balance model.</p>
            )}
          </div>
        </div>
      </details>
    </li>
  )
}

export default function HistoryScreen() {
  const [list, setList] = useState(null) // { total, items }
  const [busy, setBusy] = useState(true)
  const [failure, setFailure] = useState(null) // { message, retry }
  const [confirming, setConfirming] = useState(false)
  const demo = useData(isDemo)

  const load = useCallback(async (offset = 0) => {
    setBusy(true)
    setFailure(null)
    try {
      const page = await getHistory(offset)
      setList((old) => {
        if (offset === 0) return page
        const seen = new Set(old.items.map((i) => i.id))
        return { total: page.total, items: [...old.items, ...page.items.filter((i) => !seen.has(i.id))] }
      })
    } catch (error) {
      setFailure({ message: error.message, retry: () => load(offset) })
    } finally {
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    load()
  }, [load])

  const clear = async () => {
    setConfirming(false)
    setBusy(true)
    setFailure(null)
    try {
      await clearHistory()
      setList({ total: 0, items: [] })
    } catch (error) {
      setFailure({ message: error.message, retry: clear })
    } finally {
      setBusy(false)
    }
  }

  const items = list?.items ?? []

  return (
    <>
      <PageTitle eyebrow="Saved checks" title="History">
        {demo.data
          ? 'This is a demo: your checks are saved in this browser only, until you clear them.'
          : 'Every single check is saved on the computer running the API until you clear it.'}
      </PageTitle>

      {failure && (
        <div className="mb-4">
          <ErrorState message={failure.message} onRetry={failure.retry} />
        </div>
      )}
      {busy && !list && <Loading>Loading history…</Loading>}

      {list && list.total === 0 && (
        <div className="panel text-center">
          <h2 className="text-2xl">Nothing checked yet</h2>
          <p className="mt-2 text-sm text-ash-400">Your checks will appear here.</p>
          <a href="#check" className="btn-gold mt-5 inline-block">
            Check a transaction
          </a>
        </div>
      )}

      {items.length > 0 && (
        <>
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-ash-400">
              {list.total.toLocaleString('en-US')} {list.total === 1 ? 'check' : 'checks'}, newest first
            </p>
            {confirming ? (
              <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Confirm clearing history">
                <span className="text-sm">Delete all saved checks? This cannot be undone.</span>
                <button type="button" className="btn-gold !py-2.5" onClick={clear}>
                  Delete all
                </button>
                <button type="button" className="btn-quiet" onClick={() => setConfirming(false)}>
                  Keep them
                </button>
              </div>
            ) : (
              <button type="button" className="btn-quiet" disabled={busy} onClick={() => setConfirming(true)}>
                Clear history
              </button>
            )}
          </div>
          <ul className="space-y-3">
            {items.map((item) => (
              <Entry key={item.id} item={item} />
            ))}
          </ul>
          {items.length < list.total && (
            <div className="mt-4 text-center">
              <button type="button" className="btn-quiet" disabled={busy} onClick={() => load(items.length)}>
                {busy ? 'Loading…' : `Show more (${items.length} of ${list.total.toLocaleString('en-US')})`}
              </button>
            </div>
          )}
        </>
      )}
    </>
  )
}
