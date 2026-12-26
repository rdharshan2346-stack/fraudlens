import { money, typeLabel } from './format.js'

// One plain-English fact about the transaction for each model feature.
function fact(feature, t) {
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

export function explain({ feature, contribution }, txn) {
  const effect = contribution > 0 ? 'raised' : 'lowered'
  return { text: `${fact(feature, txn)}.`, effect: `This ${effect} the risk score.`, up: contribution > 0 }
}
