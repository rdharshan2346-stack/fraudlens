import { getResults } from '../api.js'
import { ErrorState, Loading, PageTitle, useData } from '../components/ui.jsx'
import { MODEL_NAMES } from '../format.js'

const SETS = [
  { id: 'C', title: 'Set C: no balance data', note: 'Amount, type, hour of day, merchant flag and past account activity only.' },
  { id: 'B', title: 'Set B: raw balances included', note: 'Everything except the calculated balance features.' },
  { id: 'A', title: 'Set A: every feature', note: 'Raw and calculated balance features.' },
]

const fixed = (v) => v.toFixed(3)
const count = (v) => Math.round(v).toLocaleString('en-US')

const COLUMNS = [
  ['PR-AUC (test)', (r) => fixed(r.test.pr_auc)],
  ['Precision', (r) => fixed(r.test.precision)],
  ['Recall', (r) => fixed(r.test.recall)],
  ['F1', (r) => fixed(r.test.f1)],
  ['Caught', (r) => count(r.test.tp)],
  ['Missed', (r) => count(r.test.fn)],
  ['False alarms', (r) => count(r.test.fp)],
  ['PR-AUC (validation)', (r) => fixed(r.val.pr_auc)],
  ['PR-AUC (5-fold)', (r) => `${fixed(r.cv_mean.pr_auc)} ± ${fixed(r.cv_std.pr_auc)}`],
]

// rows -> { C: [{ model, val, test, cv_mean, cv_std }], ... }
function group(rows) {
  const sets = {}
  for (const row of rows) {
    const models = (sets[row.set] ??= {})
    ;(models[row.model] ??= { model: row.model })[row.eval] = row
  }
  return Object.fromEntries(Object.entries(sets).map(([id, models]) => [id, Object.values(models)]))
}

function ModelName({ row, chosen }) {
  return (
    <>
      {MODEL_NAMES[row.model] ?? row.model}
      {chosen && <span className="ml-2 text-[10px] font-bold tracking-widest text-gold uppercase">Selected</span>}
    </>
  )
}

function SetSection({ set, rows, chosen }) {
  const honest = set.id === 'C'
  return (
    <section className={`panel ${honest ? '!border-gold' : ''}`}>
      <span
        className={`inline-block rounded-full px-3 py-1 text-[11px] font-bold tracking-widest uppercase ${
          honest ? 'bg-gold text-ink' : 'border border-ash-600 text-ash-400'
        }`}
      >
        {honest ? 'Honest result' : 'Inflated by leakage'}
      </span>
      <h2 className="mt-3 text-2xl">{set.title}</h2>
      <p className="mt-1 text-sm text-ash-400">{set.note}</p>

      {/* wide screens: table */}
      <div className="mt-4 hidden overflow-x-auto lg:block">
        <table className="w-full text-right text-sm lining-nums tabular-nums">
          <thead>
            <tr className="border-b border-ash-700 text-xs text-ash-400">
              <th scope="col" className="py-2 pr-3 text-left font-semibold">Model</th>
              {COLUMNS.map(([name]) => (
                <th key={name} scope="col" className="px-2 py-2 align-bottom font-semibold">{name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.model} className={`border-b border-ash-800 ${row === chosen ? 'bg-ash-800' : ''}`}>
                <th scope="row" className="py-3 pr-3 pl-2 text-left font-semibold">
                  <ModelName row={row} chosen={row === chosen} />
                </th>
                {COLUMNS.map(([name, cell]) => (
                  <td key={name} className="px-2 py-3 whitespace-nowrap">{cell(row)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* phones: one card per model */}
      <div className="mt-4 space-y-3 lg:hidden">
        {rows.map((row) => (
          <article key={row.model} className={`rounded-xl border p-4 ${row === chosen ? 'border-gold-deep bg-ash-800' : 'border-ash-700'}`}>
            <h3 className="text-xl">
              <ModelName row={row} chosen={row === chosen} />
            </h3>
            <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3">
              {COLUMNS.map(([name, cell]) => (
                <div key={name}>
                  <dt className="text-[11px] text-ash-400">{name}</dt>
                  <dd className="text-sm font-semibold lining-nums tabular-nums">{cell(row)}</dd>
                </div>
              ))}
            </dl>
          </article>
        ))}
      </div>
    </section>
  )
}

function Summary({ best }) {
  const { tp, fn, fp, recall, precision } = best.test
  const stats = [
    [`${Math.round(recall * 100)}%`, `of frauds caught (${count(tp)} of ${count(tp + fn)})`],
    [`${Math.round((1 - recall) * 100)}%`, `of frauds missed (${count(fn)})`],
    [`${Math.round(precision * 100)}%`, `of alerts were real fraud (${count(fp)} false alarms)`],
  ]
  return (
    <section className="rounded-2xl border border-gold-deep bg-gradient-to-br from-ash-800 to-ash-900 p-5 sm:p-7">
      <p className="eyebrow">Without balance data, detection is weak</p>
      <h2 className="mt-2 text-2xl sm:text-3xl">{MODEL_NAMES[best.model] ?? best.model}, latest time period</h2>
      <dl className="mt-4 grid gap-4 sm:grid-cols-3">
        {stats.map(([value, text]) => (
          <div key={text} className="flex flex-col-reverse justify-end">
            <dt className="text-sm text-ash-400">{text}</dt>
            <dd className="font-serif text-5xl text-gold-light lining-nums tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

export default function ResultsScreen() {
  const { data, loading, error, retry } = useData(getResults)

  let body
  if (loading) body = <Loading>Loading results…</Loading>
  else if (error) body = <ErrorState message={error} onRetry={retry} />
  else {
    const sets = group(data)
    // Same rule as src/final.py: the set C model with the best validation PR-AUC.
    const best = sets.C.reduce((a, b) => (b.val.pr_auc > a.val.pr_auc ? b : a))
    body = (
      <div className="space-y-6">
        <Summary best={best} />
        {SETS.map((set) => (
          <SetSection key={set.id} set={set} rows={sets[set.id]} chosen={set.id === 'C' ? best : null} />
        ))}
        <p className="text-xs leading-relaxed text-ash-400">
          Models train on the earliest period, set thresholds on the next and are tested on the latest. The 5-fold column
          excludes the test period. The test period has a higher fraud rate than validation, so their scores are not
          directly comparable. Source: results/final.csv.
        </p>
      </div>
    )
  }

  return (
    <>
      <PageTitle eyebrow="Model evaluation" title="Results">
        Read set C first. It is the only one that avoids balance fields, which reveal the answer in this dataset.
      </PageTitle>
      {body}
    </>
  )
}
