// The same two presets as app.py.
export const SAMPLE_FRAUD = {
  step: 1, type: 'TRANSFER', amount: 181.0,
  nameOrig: 'C1231006815', oldbalanceOrg: 181.0, newbalanceOrig: 0.0,
  nameDest: 'C1666544295', oldbalanceDest: 0.0, newbalanceDest: 0.0,
}

export const SAMPLE_NORMAL = {
  step: 10, type: 'PAYMENT', amount: 9839.64,
  nameOrig: 'C1231006816', oldbalanceOrg: 170136.0, newbalanceOrig: 160296.36,
  nameDest: 'M1979787155', oldbalanceDest: 0.0, newbalanceDest: 0.0,
}

export const TRANSACTION_TYPES = ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN']
