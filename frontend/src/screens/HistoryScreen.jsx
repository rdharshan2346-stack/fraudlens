import { PageTitle, Reasons, RiskLabel } from '../components/ui.jsx'
import { money, riskScore, typeLabel } from '../format.js'

export default function HistoryScreen({ entries, onClear }) {
  return (
    <>
      <PageTitle eyebrow="This session" title="History">
        Transactions checked in this browser tab. They are cleared when the tab is closed.
      </PageTitle>

      {entries.length === 0 ? (
        <div className="panel text-center">
          <h2 className="text-2xl">Nothing checked yet</h2>
          <p className="mt-2 text-sm text-ash-400">Your checks will appear here.</p>
          <a href="#check" className="btn-gold mt-5 inline-block">
            Check a transaction
          </a>
        </div>
      ) : (
        <>
          <div className="mb-4 flex items-center justify-between gap-4">
            <p className="text-sm text-ash-400">
              {entries.length} {entries.length === 1 ? 'check' : 'checks'}, newest first
            </p>
            <button type="button" className="btn-quiet" onClick={onClear}>
              Clear history
            </button>
          </div>
          <ul className="space-y-3">
            {entries.map(({ id, at, txn, result }) => (
              <li key={id} className="panel !p-0">
                <details className="group">
                  <summary className="grid cursor-pointer list-none grid-cols-[auto_1fr] items-center gap-x-4 gap-y-2 p-4 sm:grid-cols-[auto_1fr_auto] sm:p-5">
                    <span className="w-14 text-center">
                      <span className={`block font-serif text-4xl lining-nums tabular-nums ${result.risk_label === 'high' ? 'text-risk' : 'text-gold-light'}`}>
                        {riskScore(result.fraud_probability)}
                      </span>
                      <span className="block text-[9px] tracking-widest text-ash-400 uppercase">score</span>
                    </span>
                    <span className="min-w-0">
                      <span className="block font-semibold">
                        <span className="capitalize">{typeLabel(txn.type)}</span> · <span className="lining-nums tabular-nums">{money(txn.amount)}</span>
                      </span>
                      <span className="block text-xs break-all text-ash-400">
                        {txn.nameOrig} → {txn.nameDest}
                      </span>
                      <span className="block text-xs text-ash-400">
                        {new Date(at).toLocaleTimeString()} <span className="text-gold group-open:hidden">· Show reasons</span>
                        <span className="hidden text-gold group-open:inline">· Hide reasons</span>
                      </span>
                    </span>
                    <span className="col-start-2 sm:col-start-3">
                      <RiskLabel label={result.risk_label} />
                    </span>
                  </summary>
                  <div className="border-t border-ash-700 p-4 sm:p-5">
                    <Reasons result={result} txn={txn} />
                  </div>
                </details>
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  )
}
