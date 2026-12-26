// The only file that fetches or stores data.
//
// /api/... is proxied to the FastAPI service on 127.0.0.1:8000 (see vite.config.js).
// In demo mode the server saves nothing, so history is kept in this browser instead.
// Results and limitations are read from files in this repo.
import readme from '../../README.md?raw'
import finalCsv from '../../results/final.csv?raw'
import reliabilityCsv from '../../results/model_c_reliability.csv?raw'
import selectionCsv from '../../results/model_c_selection.csv?raw'
import testCsv from '../../results/model_c_test.csv?raw'

export const PREDICT_TIMEOUT_MS = 10_000
const HEALTH_TIMEOUT_MS = 5_000
export const HISTORY_PAGE = 50
const UPLOAD_TIMEOUT_MS = 120_000
export const UPLOAD_MAX_BYTES = 5 * 1024 * 1024
export const UPLOAD_MAX_ROWS = 10_000

const LOCAL_KEY = 'fraud-desk-history'
const LOCAL_LIMIT = 200

// A built copy is served by the API itself, so there is nothing for the visitor to start.
const NOT_RUNNING = import.meta.env.PROD
  ? 'The server did not respond. Wait a minute, then try again.'
  : 'The fraud API is not running. Start it (start.bat in the project folder), then try again.'
const UNREADABLE = 'The API sent a reply this app could not read.'

export class ApiError extends Error {}

// FastAPI's 422 body is { detail: [{ loc: ['body', field], msg }] }.
function rejectedMessage(body) {
  if (typeof body?.detail === 'string') return body.detail // a problem with a whole file
  const problems = Array.isArray(body?.detail)
    ? body.detail.map((d) => `${d.loc?.slice(1).join('.') || 'request'}: ${d.msg}`)
    : []
  return `The API rejected these values. ${problems.join('; ') || 'Check the form and try again.'}`
}

async function request(path, { timeoutMs, isValid, ...options }) {
  let response, text
  try {
    response = await fetch(`/api${path}`, { ...options, signal: AbortSignal.timeout(timeoutMs) })
    text = await response.text()
  } catch (error) {
    if (error.name === 'TimeoutError') {
      throw new ApiError(`The API did not answer within ${timeoutMs / 1000} seconds. Please try again.`)
    }
    throw new ApiError(NOT_RUNNING)
  }

  let body = null
  try {
    body = JSON.parse(text)
  } catch {
    // Error pages are plain text; the status code says what happened.
  }

  // The proxy answers 502 (503/504 behind other servers) when it cannot reach FastAPI.
  if ([502, 503, 504].includes(response.status)) throw new ApiError(NOT_RUNNING)
  if ([413, 422, 429].includes(response.status)) throw new ApiError(rejectedMessage(body))
  if (!response.ok) {
    throw new ApiError(`The API hit an error (status ${response.status}) and could not answer. Check its window for details.`)
  }
  if (!body || !isValid(body)) throw new ApiError(UNREADABLE)
  return body
}

export function getHealth() {
  return request('/health', { timeoutMs: HEALTH_TIMEOUT_MS, isValid: (b) => b.status === 'ok' })
}

export async function predict(txn) {
  const result = await request('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(txn),
    timeoutMs: PREDICT_TIMEOUT_MS,
    isValid: (b) => typeof b.fraud_probability === 'number' && Array.isArray(b.top_features),
  })
  // "saved" then means saved in this browser
  if (result.demo) result.saved = keepLocal(result, txn)
  return result
}

function readLocal() {
  try {
    const items = JSON.parse(localStorage.getItem(LOCAL_KEY))
    return Array.isArray(items) ? items : []
  } catch {
    return [] // storage switched off, or not ours
  }
}

function keepLocal(result, txn) {
  const now = new Date()
  const item = { ...result, id: `${now.getTime()}-${Math.random()}`, created_at: now.toISOString(), transaction: txn }
  try {
    localStorage.setItem(LOCAL_KEY, JSON.stringify([item, ...readLocal()].slice(0, LOCAL_LIMIT)))
    return true
  } catch {
    return false
  }
}

export async function isDemo() {
  return (await getHealth()).demo === true
}

export async function getUploadLimits() {
  const health = await getHealth()
  return { rows: health.upload_max_rows ?? UPLOAD_MAX_ROWS, bytes: health.upload_max_bytes ?? UPLOAD_MAX_BYTES }
}

// CSV text -> one object per row, numbers parsed. Quoted fields may contain commas.
function parseCsv(text) {
  const [keys, ...rows] = text
    .trim()
    .split(/\r?\n/)
    .map((line) => [...line.matchAll(/(?:^|,)("[^"]*"|[^,]*)/g)].map((m) => m[1].replace(/^"|"$/g, '')))
  return rows.map((row) =>
    Object.fromEntries(row.map((v, i) => [keys[i], v === '' || Number.isNaN(Number(v)) ? v : Number(v)])),
  )
}

// The evaluation files in results/.
export async function getResults() {
  return {
    rounds: parseCsv(finalCsv),
    selection: parseCsv(selectionCsv),
    test: parseCsv(testCsv),
    reliability: parseCsv(reliabilityCsv),
  }
}

// The bullet list under "### Limitations" in README.md.
export async function getLimitations() {
  const section = readme.split(/^### Limitations\s*$/m)[1]?.split(/^#{2,3} /m)[0]
  if (!section) throw new ApiError('README.md has no Limitations section.')
  return section
    .split(/^- /m)
    .map((item) => item.replace(/\s+/g, ' ').trim())
    .filter(Boolean)
}

// Score a CSV file. Nothing is saved on the server.
export function uploadCsv(file) {
  const body = new FormData()
  body.append('file', file)
  return request('/upload', {
    method: 'POST',
    body,
    timeoutMs: UPLOAD_TIMEOUT_MS,
    isValid: (b) => Array.isArray(b.riskiest) && typeof b.results_csv === 'string',
  })
}

// Saved checks, newest first.
export async function getHistory(offset = 0) {
  if (await isDemo()) {
    const items = readLocal()
    return { total: items.length, items: items.slice(offset, offset + HISTORY_PAGE) }
  }
  return request(`/history?limit=${HISTORY_PAGE}&offset=${offset}`, {
    timeoutMs: HEALTH_TIMEOUT_MS,
    isValid: (b) => Array.isArray(b.items),
  })
}

export async function clearHistory() {
  if (await isDemo()) {
    const deleted = readLocal().length
    localStorage.removeItem(LOCAL_KEY)
    return { deleted }
  }
  return request('/history', {
    method: 'DELETE',
    timeoutMs: HEALTH_TIMEOUT_MS,
    isValid: (b) => typeof b.deleted === 'number',
  })
}
