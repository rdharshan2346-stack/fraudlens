import { TRANSACTION_TYPES } from './samples.js'

export const NUMBER_FIELDS = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']

export const toForm = (txn) => Object.fromEntries(Object.entries(txn).map(([k, v]) => [k, String(v)]))

// Returns { errors, txn }. txn has the types api/main.py expects.
export function validate(form) {
  const errors = {}
  const txn = { type: form.type }

  const step = Number(form.step.trim())
  if (form.step.trim() === '' || !Number.isInteger(step) || step < 1 || step > 744) {
    errors.step = 'Enter a whole number from 1 to 744.'
  }
  txn.step = step

  if (!TRANSACTION_TYPES.includes(form.type)) errors.type = 'Choose a transaction type.'

  for (const name of NUMBER_FIELDS) {
    const raw = form[name].trim()
    const value = Number(raw)
    if (raw === '') errors[name] = 'This field is required.'
    else if (!Number.isFinite(value)) errors[name] = 'Enter a number, such as 2500.00 (no commas).'
    else if (value < 0) errors[name] = 'This cannot be negative.'
    txn[name] = value
  }

  for (const name of ['nameOrig', 'nameDest']) {
    txn[name] = form[name].trim()
    if (!txn[name]) errors[name] = 'Enter an account ID.'
  }

  return { errors, txn }
}
