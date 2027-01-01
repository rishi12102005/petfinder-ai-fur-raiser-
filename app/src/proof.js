/**
 * Proof of care. Pledged money is held for each need and released only up to the value of its receipts.
 * Everything here is simulated. In real use a person or a partner clinic must check each receipt.
 */

export function careStatus(milestone, receiptSen = 0) {
	const fundedSen = Math.max(0, milestone.fundedSen);
	const releasedSen = Math.min(fundedSen, Math.max(0, receiptSen));
	const heldSen = fundedSen - releasedSen;
	const stage = fundedSen === 0 ? 'open' : heldSen === 0 ? 'proven' : 'held';
	return { fundedSen, releasedSen, heldSen, stage };
}

export function sampleReceiptSen(milestone, months = 1) {
	return milestone.id === 'food_shelter' ? Math.round(milestone.goalSen / Math.max(1, months)) : milestone.goalSen;
}

export function addReceipt(receipts, milestone, amountSen) {
	if (!Number.isSafeInteger(amountSen) || amountSen <= 0) return receipts;
	const total = Math.min(milestone.goalSen, (receipts[milestone.id] ?? 0) + amountSen);
	return { ...receipts, [milestone.id]: total };
}

export function proofTotals(milestones, receipts = {}) {
	return milestones.reduce((sum, m) => {
		const s = careStatus(m, receipts[m.id]);
		return { fundedSen: sum.fundedSen + s.fundedSen, heldSen: sum.heldSen + s.heldSen, releasedSen: sum.releasedSen + s.releasedSen };
	}, { fundedSen: 0, heldSen: 0, releasedSen: 0 });
}
