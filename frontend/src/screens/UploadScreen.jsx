import { useRef, useState } from 'react'
import { getUploadLimits, UPLOAD_MAX_BYTES, UPLOAD_MAX_ROWS, uploadCsv } from '../api.js'
import { ErrorState, Loading, ModelTag, PageTitle, RiskLabel, useData, WITH_BALANCES } from '../components/ui.jsx'
import { money, riskScore, typeLabel } from '../format.js'
import { SAMPLE_FRAUD, SAMPLE_NORMAL } from '../samples.js'

const ERRORS_SHOWN = 50

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  const link = Object.assign(document.createElement('a'), { href: url, download: name })
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function template() {
  const columns = Object.keys(SAMPLE_FRAUD)
  const rows = [SAMPLE_FRAUD, SAMPLE_NORMAL].map((t) => columns.map((c) => t[c]).join(','))
  return [columns.join(','), ...rows, ''].join('\n')
}

function Counts({ counts }) {
  return (
    <dl className="grid grid-cols-3 gap-3">
      {['high', 'medium', 'low'].map((label) => (
        <div key={label} className="flex flex-col-reverse items-center rounded-xl border border-ash-700 bg-ash-900 px-1 py-3 sm:p-4">
          <dt className="text-[10px] font-bold whitespace-nowrap text-ash-400 uppercase sm:text-[11px] sm:tracking-widest">{label} risk</dt>
          <dd
            className={`font-serif text-4xl lining-nums tabular-nums ${
              label === 'high' && counts.high > 0 ? 'text-risk' : label === 'medium' ? 'text-gold-light' : 'text-ash-100'
            }`}
          >
            {counts[label].toLocaleString('en-US')}
          </dd>
        </div>
      ))}
    </dl>
  )
}

function Riskiest({ rows }) {
  return (
    <section className="panel">
      <h2 className="text-2xl">Riskiest rows</h2>
      <ul className="mt-3 divide-y divide-ash-700">
        {rows.map((row) => (
          <li key={row.line} className="grid grid-cols-[auto_1fr] items-center gap-x-4 gap-y-2 py-3 sm:grid-cols-[auto_1fr_auto]">
            <span className="w-12 text-center">
              <span className={`block font-serif text-3xl lining-nums tabular-nums ${row.risk_label === 'high' ? 'text-risk' : 'text-gold-light'}`}>
                {riskScore(row.fraud_probability)}
              </span>
              <span className="block text-[9px] tracking-widest text-ash-400 uppercase">score</span>
            </span>
            <span className="min-w-0 text-sm">
              <span className="block font-semibold">
                <span className="capitalize">{typeLabel(row.transaction.type)}</span> ·{' '}
                <span className="tabular-nums">{money(row.transaction.amount)}</span>
              </span>
              <span className="block text-xs break-all text-ash-400">
                Line {row.line} · {row.transaction.nameOrig} → {row.transaction.nameDest}
              </span>
            </span>
            <span className="col-start-2 sm:col-start-3">
              <RiskLabel label={row.risk_label} />
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export default function UploadScreen() {
  const [file, setFile] = useState(null)
  const [state, setState] = useState({ status: 'idle' })
  const request = useRef(0)
  // the server's own limits (smaller in the demo); the usual ones until it answers
  const limits = useData(getUploadLimits).data ?? { rows: UPLOAD_MAX_ROWS, bytes: UPLOAD_MAX_BYTES }

  const send = async (chosen) => {
    const id = ++request.current
    if (chosen.size > limits.bytes) {
      const size = limits.bytes >= 1024 * 1024 ? `${limits.bytes / 1024 / 1024} MB` : `${limits.bytes / 1024} KB`
      setState({ status: 'error', message: `The file is larger than ${size}.` })
      return
    }
    setState({ status: 'loading' })
    try {
      const data = await uploadCsv(chosen)
      if (id === request.current) setState({ status: 'done', data })
    } catch (error) {
      if (id === request.current) setState({ status: 'error', message: error.message })
    }
  }

  const choose = (event) => {
    const chosen = event.target.files[0]
    event.target.value = '' // so picking the same file again (after fixing it) works
    if (!chosen) return
    setFile(chosen)
    send(chosen)
  }

  const { status, data } = state

  return (
    <>
      <PageTitle eyebrow="Batch screening" title="Upload a file">
        Score up to {limits.rows.toLocaleString('en-US')} transactions from a CSV in PaySim column format. Uploaded rows
        are not added to History.
      </PageTitle>
      <p className="-mt-3 mb-6 flex flex-wrap items-center gap-3 text-sm text-ash-400">
        <ModelTag>{WITH_BALANCES}</ModelTag>
        Uploads are scored by this model only. Its scores look far better than real life would.
      </p>

      <div className="space-y-6">
        <section className="panel">
          <div className="flex flex-wrap gap-3">
            <label className={`btn-gold focus-within:outline-2 focus-within:outline-gold-light ${status === 'loading' ? 'pointer-events-none opacity-60' : ''}`}>
              Choose a CSV file
              <input type="file" accept=".csv,text/csv" className="sr-only" disabled={status === 'loading'} onChange={choose} />
            </label>
            <button type="button" className="btn-quiet" onClick={() => download('transactions-template.csv', template())}>
              Download a template
            </button>
          </div>
          {file && <p className="mt-3 text-sm break-all text-ash-400">Selected: {file.name}</p>}
          <p className="mt-3 text-xs leading-relaxed text-ash-400">
            The first line must name these columns: <code className="break-words">{Object.keys(SAMPLE_FRAUD).join(', ')}</code>.
            Extra columns such as isFraud are ignored.
          </p>
        </section>

        {status === 'loading' && <Loading>Scoring the file…</Loading>}
        {status === 'error' && <ErrorState message={state.message} onRetry={() => send(file)} />}

        {status === 'done' && (
          <div aria-live="polite" className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-sm">
                <strong>{data.scored.toLocaleString('en-US')}</strong> {data.scored === 1 ? 'row' : 'rows'} scored
                {data.rejected > 0 && (
                  <span className="text-gold-light">
                    , <strong>{data.rejected.toLocaleString('en-US')}</strong> rejected
                  </span>
                )}
              </p>
              <button type="button" className="btn-gold" onClick={() => download(`${file.name.replace(/\.csv$/i, '')}-scored.csv`, data.results_csv)}>
                Download results
              </button>
            </div>
            <Counts counts={data.counts} />

            {data.rejected > 0 && (
              <section className="panel !border-gold-deep">
                <h2 className="text-2xl">Rows that could not be scored</h2>
                <ul className="mt-3 space-y-2 text-sm">
                  {data.errors.slice(0, ERRORS_SHOWN).map((e) => (
                    <li key={e.line} className="break-words">
                      <span className="font-semibold text-gold-light">Line {e.line}:</span> {e.message}
                    </li>
                  ))}
                </ul>
                {data.rejected > ERRORS_SHOWN && (
                  <p className="mt-3 text-xs text-ash-400">
                    Showing the first {ERRORS_SHOWN}. All of them are in the downloaded results.
                  </p>
                )}
              </section>
            )}

            {data.riskiest.length > 0 && <Riskiest rows={data.riskiest} />}
          </div>
        )}
      </div>
    </>
  )
}
