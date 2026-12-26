import { useEffect, useRef, useState } from 'react'
import { getHealth, predict } from '../api.js'
import Gauge from '../components/Gauge.jsx'
import { ErrorState, PageTitle, Reasons, RiskLabel, useData } from '../components/ui.jsx'
import { MODEL_NAMES, riskScore, typeLabel } from '../format.js'
import { SAMPLE_FRAUD, SAMPLE_NORMAL, TRANSACTION_TYPES } from '../samples.js'
import { toForm, validate } from '../validation.js'

const GROUPS = [
  { title: 'Transaction', fields: [['step', 'Hour of simulation'], ['type', 'Type'], ['amount', 'Amount']] },
  { title: 'Sender', fields: [['nameOrig', 'Account ID'], ['oldbalanceOrg', 'Balance before'], ['newbalanceOrig', 'Balance after']] },
  { title: 'Receiver', fields: [['nameDest', 'Account ID'], ['oldbalanceDest', 'Balance before'], ['newbalanceDest', 'Balance after']] },
]

const EMPTY = Object.fromEntries(GROUPS.flatMap((g) => g.fields.map(([name]) => [name, ''])))

// Shown while waiting; admits it when the API is slow.
function Waiting() {
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 3000)
    return () => clearTimeout(timer)
  }, [])
  return (
    <p className="mt-2 text-center text-sm text-ash-400">
      {slow ? 'The API is taking longer than usual. Still waiting…' : 'Checking the transaction…'}
    </p>
  )
}

export default function CheckScreen() {
  const [form, setForm] = useState({ ...EMPTY, type: 'TRANSFER' })
  const [errors, setErrors] = useState({})
  const [check, setCheck] = useState({ status: 'idle' })
  const request = useRef(0)
  const resultRef = useRef(null)
  const health = useData(getHealth)

  // Any change to the inputs discards the old (or in-flight) result.
  const replaceForm = (next) => {
    request.current += 1
    setForm(next)
    setCheck({ status: 'idle' })
  }

  const loadSample = (sample) => {
    replaceForm(toForm(sample))
    setErrors({})
  }

  const setField = (name, value) => {
    replaceForm({ ...form, [name]: value })
    setErrors(({ [name]: _, ...rest }) => rest)
  }

  const send = async (txn) => {
    const id = ++request.current
    setCheck({ status: 'loading' })
    if (window.matchMedia('(max-width: 1023px)').matches) {
      resultRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
    try {
      const result = await predict(txn)
      if (id !== request.current) return
      setCheck({ status: 'done', result, txn })
      if (health.error) health.retry() // the API is back: clear the warning
    } catch (error) {
      if (id === request.current) setCheck({ status: 'error', message: error.message, txn })
    }
  }

  const submit = (event) => {
    event.preventDefault()
    const { errors: found, txn } = validate(form)
    setErrors(found)
    const first = Object.keys(EMPTY).find((name) => found[name])
    if (first) {
      setCheck({ status: 'idle' })
      document.getElementById(first).focus()
      return
    }
    send(txn)
  }

  const { status, result, txn } = check
  const invalid = Object.keys(errors).length

  return (
    <>
      <PageTitle eyebrow="Screening" title="Check a transaction">
        Enter one payment to get a risk score and the three things that drove it.
      </PageTitle>

      {/* not while the result panel is already showing a failure, to avoid saying it twice */}
      {health.error && status !== 'error' && (
        <div className="mb-6">
          <ErrorState message={health.error} onRetry={health.retry} />
        </div>
      )}

      <div className="grid items-start gap-6 lg:grid-cols-[1.25fr_1fr]">
        <form className="panel" onSubmit={submit} noValidate>
          <div className="grid grid-cols-2 gap-3">
            <button type="button" className="btn-quiet" onClick={() => loadSample(SAMPLE_FRAUD)}>
              Sample fraud
            </button>
            <button type="button" className="btn-quiet" onClick={() => loadSample(SAMPLE_NORMAL)}>
              Sample normal
            </button>
          </div>

          {GROUPS.map((group) => (
            <fieldset key={group.title} className="mt-6">
              <legend className="mb-3 w-full border-b border-ash-700 pb-1 font-serif text-xl text-gold-light">
                {group.title}
              </legend>
              <div className="grid grid-cols-2 gap-x-3 gap-y-4 sm:grid-cols-3 sm:gap-x-4">
                {group.fields.map(([name, label]) => {
                  // phones: account IDs and the amount get a full row; pairs sit side by side
                  const wide = name.startsWith('name') || name === 'amount' ? 'col-span-2 sm:col-span-1' : ''
                  const props = {
                    id: name,
                    name,
                    className: 'field',
                    value: form[name],
                    onChange: (e) => setField(name, e.target.value),
                    'aria-invalid': Boolean(errors[name]),
                    'aria-describedby': errors[name] ? `${name}-error` : undefined,
                  }
                  return (
                    <div key={name} className={`flex min-w-0 flex-col ${wide}`}>
                      <label htmlFor={name} className="mb-1.5 block text-sm font-semibold">
                        {label}
                        <span className="block font-mono text-[11px] font-normal text-ash-400">{name}</span>
                      </label>
                      {name === 'type' ? (
                        <select {...props} className="field capitalize">
                          {TRANSACTION_TYPES.map((t) => (
                            <option key={t} value={t}>
                              {typeLabel(t)}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          {...props}
                          inputMode={name.startsWith('name') ? 'text' : name === 'step' ? 'numeric' : 'decimal'}
                          autoComplete="off"
                          spellCheck="false"
                        />
                      )}
                      {errors[name] && (
                        <p id={`${name}-error`} className="mt-1 text-xs text-gold-light">
                          {errors[name]}
                        </p>
                      )}
                    </div>
                  )
                })}
              </div>
            </fieldset>
          ))}

          {invalid > 0 && (
            <p role="alert" className="mt-5 text-sm font-semibold text-gold-light">
              Please correct {invalid === 1 ? 'the highlighted field' : `the ${invalid} highlighted fields`}.
            </p>
          )}
          <button type="submit" className="btn-gold mt-6 w-full" disabled={status === 'loading'}>
            {status === 'loading' ? 'Checking…' : 'Check transaction'}
          </button>
        </form>

        <section ref={resultRef} aria-live="polite" className="panel scroll-mt-20 lg:sticky lg:top-24">
          <Gauge score={status === 'done' ? riskScore(result.fraud_probability) : null} label={result?.risk_label} loading={status === 'loading'} />

          {status === 'idle' && <p className="mt-2 text-center text-sm text-ash-400">Load a sample or fill in the form to see a score.</p>}
          {status === 'loading' && <Waiting />}
          {status === 'error' && (
            <div className="mt-4">
              <ErrorState message={check.message} onRetry={() => send(txn)} />
            </div>
          )}
          {status === 'done' && (
            <>
              <div className="mt-1 text-center">
                <RiskLabel label={result.risk_label} />
              </div>
              <h2 className="mt-6 mb-3 border-b border-ash-700 pb-1 text-xl text-gold-light">Top three reasons</h2>
              <Reasons result={result} txn={txn} />
              <p className="mt-4 text-xs text-ash-400">Scored by: {MODEL_NAMES[result.model_used] ?? result.model_used}</p>
              {result.saved === false && (
                <p role="alert" className="mt-2 text-xs font-semibold text-gold-light">
                  This check could not be saved to history.
                </p>
              )}
            </>
          )}

          <p className="mt-5 border-t border-ash-700 pt-4 text-xs leading-relaxed text-ash-400">
            {health.data && `Current API model: ${MODEL_NAMES[health.data.model] ?? health.data.model}. `}
            {health.loading && 'Contacting the API… '}
            {health.error && 'Model status is unavailable. '}
            The model relies on balance fields that give the answer away, so treat scores as a demonstration.{' '}
            <a href="#results" className="text-gold underline underline-offset-2">
              See the honest results
            </a>
            .
          </p>
        </section>
      </div>
    </>
  )
}
