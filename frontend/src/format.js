export const money = (value) =>
  value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

export const typeLabel = (type) => type.replace('_', ' ').toLowerCase()

export const riskScore = (probability) => Math.round(probability * 100)

export const MODEL_NAMES = {
  logistic_regression: 'Logistic regression',
  random_forest: 'Random forest',
  xgboost: 'XGBoost',
  sample_rule: 'Sample rule (not a model)',
}
