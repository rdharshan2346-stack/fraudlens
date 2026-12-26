// The only file that fetches or stores data.
//
// /api/... is proxied to the FastAPI service on 127.0.0.1:8000 (see vite.config.js).
// Results and limitations are read from files in this repo.
import readme from '../../README.md?raw'
import finalCsv from '../../results/final.csv?raw'

export const PREDICT_TIMEOUT_MS = 10_000
const HEALTH_TIMEOUT_MS = 5_000

const NOT_RUNNING = 'The fraud API is not running. Start it (start.bat in the project folder), then try again.'
const UNREADABLE = 'The API sent a reply this app could not read.'

export class ApiError extends Error {}

// FastAPI's 422 body is { detail: [{ loc: ['body', field], msg }] }.
function rejectedMessage(body) {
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
  if (response.status === 422) throw new ApiError(rejectedMessage(body))
  if (!response.ok) {
    throw new ApiError(`The API hit an error (status ${response.status}) and could not answer. Check its window for details.`)
  }
  if (!body || !isValid(body)) throw new ApiError(UNREADABLE)
  return body
}

export function getHealth() {
  return request('/health', { timeoutMs: HEALTH_TIMEOUT_MS, isValid: (b) => b.status === 'ok' })
}

export function predict(txn) {
  return request('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(txn),
    timeoutMs: PREDICT_TIMEOUT_MS,
    isValid: (b) => typeof b.fraud_probability === 'number' && Array.isArray(b.top_features),
  })
}

// results/final.csv -> one object per row, numbers parsed.
export async function getResults() {
  const [header, ...lines] = finalCsv.trim().split(/\r?\n/)
  const keys = header.split(',')
  return lines.map((line) =>
    Object.fromEntries(line.split(',').map((v, i) => [keys[i], Number.isNaN(Number(v)) ? v : Number(v)])),
  )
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

// Checks made in this browser tab. The key is versioned so that entries saved by
// the earlier sample-data build never appear.
const HISTORY_KEY = 'fraud-desk-history-v2'

export function loadHistory() {
  try {
    sessionStorage.removeItem('fraud-desk-history')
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
