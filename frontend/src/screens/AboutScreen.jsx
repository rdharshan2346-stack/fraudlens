import { getLimitations, isDemo } from '../api.js'
import { ErrorState, Loading, PageTitle, useData } from '../components/ui.jsx'

const STEPS = [
  ['Learn', 'Models study PaySim, a simulated log of mobile-money transactions in which fraud is very rare.'],
  ['Score', 'Two models score each check from 0 to 100. One uses account balances; the other never sees them.'],
  [
    'Label',
    'With balances, 70 or more is high risk and 30 or more is medium. Without balances there is one threshold of its own, marked on its gauge.',
  ],
  ['Explain', 'SHAP measures how much each feature pushed a score up or down. The three largest are shown for each model.'],
]

// Just the **bold** and `code` markers used in the README.
function Markdown({ text }) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).map((part, i) => {
    if (part.startsWith('**')) return <strong key={i} className="text-gold-light">{part.slice(2, -2)}</strong>
    if (part.startsWith('`')) return <code key={i} className="rounded bg-ash-800 px-1 py-0.5 text-[0.85em]">{part.slice(1, -1)}</code>
    return part
  })
}

export default function AboutScreen() {
  const { data, loading, error, retry } = useData(getLimitations)
  const demo = useData(isDemo)

  return (
    <>
      <PageTitle eyebrow="Background" title="About">
        A demonstration of transaction fraud screening. It is not a live banking system.
      </PageTitle>

      <section className="panel">
        <h2 className="text-2xl">How it works</h2>
        <ol className="mt-4 grid gap-4 sm:grid-cols-2">
          {STEPS.map(([title, text], i) => (
            <li key={title} className="rounded-xl border border-ash-700 bg-ash-800 p-4">
              <h3 className="text-xl text-gold-light">
                {i + 1}. {title}
              </h3>
              <p className="mt-1 text-sm leading-relaxed text-ash-400">{text}</p>
            </li>
          ))}
        </ol>
        <p className="mt-4 text-sm leading-relaxed text-ash-400">
          Scores and reasons come from the fraud API {demo.data ? 'on this demo server' : 'running on your computer'}.
          Balances give the answer away in this
          dataset, so the “uses balances” score flatters itself. The “no balances” model looks up what each account did
          earlier in the PaySim log, using only hours before the transaction; checks made here are never added to that
          record. It is the more honest score and still misses most fraud. Uploaded files are scored with balances only.
        </p>
      </section>

      <section className="mt-6">
        <h2 className="mb-3 text-2xl">Limitations</h2>
        {loading && <Loading>Loading limitations…</Loading>}
        {error && <ErrorState message={error} onRetry={retry} />}
        {data && (
          <ul className="panel space-y-4">
            {data.map((item) => (
              <li key={item} className="flex gap-3 text-sm leading-relaxed">
                <span aria-hidden="true" className="text-gold">◆</span>
                <p>
                  <Markdown text={item} />
                </p>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  )
}
