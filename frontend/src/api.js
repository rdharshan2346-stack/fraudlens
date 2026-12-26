// The ONLY file that fetches or stores data. Today every call returns sample data
// in the same shape as api/main.py.
//
// To connect the real API, change this file only:
//   1. set IS_MOCK to false;
//   2. make predict() POST the transaction to '/api/predict' and getHealth() GET
//      '/api/health' (vite.config.js already proxies /api to FastAPI), throwing
//      ApiError on a network failure or a non-2xx status.
// getResults() and getLimitations() read files in this repo and can stay as they are.
//
// To see the error states, add ?fail=predict, ?fail=results or ?fail=about to the URL.
import readme from '../../README.md?raw'
import finalCsv from '../../results/final.csv?raw'
import { SAMPLE_FRAUD, SAMPLE_NORMAL } from './samples.js'

export const IS_MOCK = true

export class ApiError extends Error {}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function respond(name, ms, build) {
  await wait(ms)
  if (new URLSearchParams(window.location.search).get('fail') === name) {
    throw new ApiError('The service did not respond. This is a simulated failure.')
  }
  return build()
}

// GET /health
export async function getHealth() {
  return respond('health', 150, () => ({ status: 'ok', model: 'random_forest' }))
}

// Responses the current model really returned for the two sample buttons.
const RECORDED = [
  [SAMPLE_FRAUD, 0.8733, 'high', [['errorBalanceOrig', 0.4137], ['accountEmptied', 0.1629], ['newbalanceOrig', 0.1147]]],
  [SAMPLE_NORMAL, 0.0, 'low', [['errorBalanceOrig', 0.0878], ['accountEmptied', -0.0693], ['newbalanceOrig', -0.0647]]],
]

// Stand-in for any other input: a rule of thumb, NOT the model.
function ruleOfThumb(txn) {
  const movesMoney = txn.type === 'TRANSFER' || txn.type === 'CASH_OUT'
  const toMerchant = txn.nameDest.startsWith('M')
  const emptied = txn.oldbalanceOrg > 0 && txn.newbalanceOrig === 0
  const addsUp = Math.abs(txn.oldbalanceOrg - txn.amount - txn.newbalanceOrig) < 0.01

  if (!movesMoney) return [0.02, [[`type_${txn.type}`, -0.21], ['accountEmptied', -0.06], ['amount', -0.02]]]
  if (toMerchant) return [0.04, [['destIsMerchant', -0.24], [`type_${txn.type}`, 0.05], ['amount', -0.02]]]
  if (emptied && addsUp) return [0.91, [['errorBalanceOrig', 0.4], ['accountEmptied', 0.18], [`type_${txn.type}`, 0.09]]]
  if (emptied) return [0.52, [['accountEmptied', 0.22], ['errorBalanceOrig', -0.1], [`type_${txn.type}`, 0.08]]]
  return [0.08, [['accountEmptied', -0.12], [`type_${txn.type}`, 0.06], ['errorBalanceOrig', -0.04]]]
}

// POST /predict
export async function predict(txn) {
  return respond('predict', 700, () => {
    const match = RECORDED.find(([sample]) => Object.keys(sample).every((k) => sample[k] === txn[k]))
    let probability, label, features
    if (match) {
      ;[, probability, label, features] = match
    } else {
      ;[probability, features] = ruleOfThumb(txn)
      label = probability >= 0.7 ? 'high' : probability >= 0.3 ? 'medium' : 'low'
    }
    return {
      fraud_probability: probability,
      risk_label: label,
      model_used: match ? 'random_forest' : 'sample_rule',
      top_features: features.map(([feature, contribution]) => ({ feature, contribution })),
    }
  })
}

// results/final.csv -> one object per row, numbers parsed.
export async function getResults() {
  return respond('results', 350, () => {
    const [header, ...lines] = finalCsv.trim().split(/\r?\n/)
    const keys = header.split(',')
    return lines.map((line) =>
      Object.fromEntries(line.split(',').map((v, i) => [keys[i], Number.isNaN(Number(v)) ? v : Number(v)])),
    )
  })
}

// The bullet list under "### Limitations" in README.md.
export async function getLimitations() {
  return respond('about', 250, () => {
    const section = readme.split(/^### Limitations\s*$/m)[1]?.split(/^#{2,3} /m)[0]
    if (!section) throw new ApiError('README.md has no Limitations section.')
    return section
      .split(/^- /m)
      .map((item) => item.replace(/\s+/g, ' ').trim())
      .filter(Boolean)
  })
}

// Checks made in this browser tab.
const HISTORY_KEY = 'fraud-desk-history'

export function loadHistory() {
  try {
    return JSON.parse(sessionStorage.getItem(HISTORY_KEY)) ?? []
  } catch {
    return []
  }
}

export function saveHistory(entries) {
  try {
    sessionStorage.setItem(HISTORY_KEY, JSON.stringify(entries))
  } catch {
    // Storage can be blocked; history then lasts until the page is reloaded.
  }
}
