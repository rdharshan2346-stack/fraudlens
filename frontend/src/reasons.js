import { money, typeLabel } from './format.js'

const times = (n, word) => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`
const ratio = (v) => `${v >= 100 ? Math.round(v).toLocaleString('en-US') : v.toFixed(v >= 10 ? 0 : 1)} times`

// Facts for the no-balance model. The API sends each feature's value with it.
const HISTORY_FACTS = {
  sender_past_count: (v) => (v ? `The sender had made ${times(v, 'earlier payment')}` : 'The sender has no earlier payments in the log'),
  sender_past_amount: (v) => (v ? `The sender had sent ${money(v)} in total before` : 'The sender had not sent any money before'),
  sender_hours_since_last: (v) => (v < 0 ? 'The sender has no earlier payment in the log' : `The sender last sent money ${times(v, 'hour')} earlier`),
  sender_past_receivers: (v) => (v ? `The sender had paid ${times(v, 'different account')} before` : 'The sender had not paid anyone before'),
  receiver_past_count: (v) => (v ? `The receiver had been paid ${times(v, 'time')} before` : 'The receiver has no earlier incoming payments in the log'),
  receiver_past_amount: (v) => (v ? `The receiver had taken in ${money(v)} before` : 'The receiver had not taken in any money before'),
  receiver_hours_since_last: (v) => (v < 0 ? 'The receiver had never been paid before' : `The receiver was last paid ${times(v, 'hour')} earlier`),
  receiver_past_senders: (v) => (v ? `The receiver had been paid by ${times(v, 'different account')}` : 'Nobody had paid the receiver before'),
  pair_past_count: (v) => (v ? `These two accounts had dealt with each other ${times(v, 'time')} before` : 'These two accounts had not dealt with each other before'),
  receiver_count_24h: (v) => (v ? `The receiver was paid ${times(v, 'time')} in the 24 hours before` : 'The receiver got nothing in the 24 hours before'),
  receiver_amount_24h: (v) => (v ? `The receiver took in ${money(v)} in the 24 hours before` : 'The receiver took in nothing in the 24 hours before'),
  amount_vs_receiver_mean: (v) =>
    v < 0 ? 'The receiver has no earlier payments to compare the amount with' : `The amount is ${ratio(v)} the receiver’s average incoming payment`,
  amount_vs_receiver_max: (v) =>
    v < 0 ? 'The receiver has no earlier payments to compare the amount with' : `The amount is ${ratio(v)} the largest the receiver had been paid`,
}

// One plain-English fact about the transaction for each model feature.
function fact(feature, t, value) {
  if (feature in HISTORY_FACTS) return HISTORY_FACTS[feature](value)
  if (feature === 'hour_of_day') return `It happened in hour ${t.step % 24} of the simulated day`
  if (feature.startsWith('type_')) {
    const type = feature.slice(5)
    return `This ${t.type === type ? 'is' : 'is not'} a ${typeLabel(type)}`
  }
  const sent = t.oldbalanceOrg - t.amount - t.newbalanceOrig
  const received = t.oldbalanceDest + t.amount - t.newbalanceDest
  // The model's two balance checks assume money leaves the sender. A cash in raises
  // the balance, so say so instead of calling correct balances a mismatch.
  const isCashInToSender = t.type === 'CASH_IN' && Math.abs(t.oldbalanceOrg + t.amount - t.newbalanceOrig) < 0.01
  const facts = {
    errorBalanceOrig: isCashInToSender
      ? 'The sender’s balance rises by the amount (a cash in), which the model’s money-out check counts as a mismatch'
      : Math.abs(sent) < 0.01
        ? 'The sender’s balance falls by exactly the amount sent'
        : `The sender’s balances do not match the amount (off by ${money(Math.abs(sent))})`,
    errorBalanceDest:
      Math.abs(received) < 0.01
        ? 'The receiver’s balance rises by exactly the amount sent'
        : `The receiver’s balances do not match the amount (off by ${money(Math.abs(received))})`,
    accountEmptied:
      t.oldbalanceOrg > 0 && t.newbalanceOrig === 0
        ? 'The payment empties the sender’s account'
        : 'The sender’s account is not emptied',
    newbalanceOrig: t.newbalanceOrig === 0 ? 'The sender is left with nothing' : `The sender is left with ${money(t.newbalanceOrig)}`,
    oldbalanceOrg: `The sender held ${money(t.oldbalanceOrg)} beforehand`,
    oldbalanceDest: `The receiver held ${money(t.oldbalanceDest)} beforehand`,
    newbalanceDest: `The receiver holds ${money(t.newbalanceDest)} afterwards`,
    amount: `The amount is ${money(t.amount)}`,
    destIsMerchant: t.nameDest.startsWith('M') ? 'The money goes to a merchant' : 'The money goes to a person, not a merchant',
    step: `It happened in hour ${t.step} of the simulation`,
    senderDegree: 'The sender’s past links to other accounts',
    receiverDegree: 'The receiver’s past links to other accounts',
    repeatLinkCount: 'How often these two accounts deal with each other',
  }
  return facts[feature] ?? `The value of ${feature}`
}

export function explain({ feature, contribution, value }, txn) {
  const effect = contribution > 0 ? 'raised' : 'lowered'
  return { text: `${fact(feature, txn, value)}.`, effect: `This ${effect} the risk score.`, up: contribution > 0 }
}
