import { useEffect, useState } from 'react'
import { IS_MOCK, loadHistory, saveHistory } from './api.js'
import AboutScreen from './screens/AboutScreen.jsx'
import CheckScreen from './screens/CheckScreen.jsx'
import HistoryScreen from './screens/HistoryScreen.jsx'
import ResultsScreen from './screens/ResultsScreen.jsx'

const TABS = [
  ['check', 'Check'],
  ['history', 'History'],
  ['results', 'Results'],
  ['about', 'About'],
]

const currentTab = () => TABS.find(([id]) => `#${id}` === window.location.hash)?.[0] ?? 'check'

function Tabs({ tab, count, className, label }) {
  return (
    <nav aria-label={label} className={className}>
      {TABS.map(([id, name]) => (
        <a
          key={id}
          href={`#${id}`}
          aria-current={tab === id ? 'page' : undefined}
          className={`flex-1 px-4 py-3 text-center text-sm font-semibold tracking-wide whitespace-nowrap transition ${
            tab === id ? 'text-gold-light shadow-[inset_0_-2px_0_var(--color-gold)]' : 'text-ash-400 hover:text-ash-100'
          }`}
        >
          {name}
          {id === 'history' && count > 0 && <span className="ml-1.5 text-xs tabular-nums">({count})</span>}
        </a>
      ))}
    </nav>
  )
}

export default function App() {
  const [tab, setTab] = useState(currentTab)
  const [history, setHistory] = useState(loadHistory)

  useEffect(() => {
    const onHash = () => {
      setTab(currentTab())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => saveHistory(history), [history])

  const addCheck = (txn, result) =>
    setHistory((h) => [{ id: `${Date.now()}-${h.length}`, at: Date.now(), txn, result }, ...h])

  return (
    <div className="min-h-dvh pb-20 md:pb-0">
      <header className="sticky top-0 z-10 border-b border-ash-700 bg-ink">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
          <a href="#check" className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="size-8" />
            <span className="font-serif text-2xl font-semibold tracking-wide whitespace-nowrap">Fraud Desk</span>
          </a>
          <Tabs tab={tab} count={history.length} label="Main" className="hidden self-stretch md:flex md:items-stretch md:[&>a]:flex md:[&>a]:items-center" />
          {IS_MOCK && (
            <span className="rounded-full border border-dashed border-gold px-3 py-1 text-[10px] font-bold tracking-[0.18em] whitespace-nowrap text-gold-light uppercase">
              Sample data
            </span>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-10">
        {/* kept mounted so the form and result survive switching tabs */}
        <div hidden={tab !== 'check'}>
          <CheckScreen onChecked={addCheck} />
        </div>
        {tab === 'history' && <HistoryScreen entries={history} onClear={() => setHistory([])} />}
        {tab === 'results' && <ResultsScreen />}
        {tab === 'about' && <AboutScreen />}
      </main>

      <Tabs tab={tab} count={history.length} label="Main, bottom" className="fixed inset-x-0 bottom-0 z-10 flex border-t border-ash-700 bg-ash-900 pb-[env(safe-area-inset-bottom)] md:hidden" />
    </div>
  )
}
