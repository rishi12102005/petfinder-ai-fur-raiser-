// The visitor's currency. Inside the app every amount stays in ringgit, which is what the model and the
// share links use. Only what is shown and typed is converted, at the rate the visitor enters.
const KEY = 'fur-raiser-currency';
const valid = (c) => !!c && /^[A-Z]{3}$/.test(c.code) && Number.isFinite(c.rate) && c.rate >= 0.001 && c.rate <= 100_000;
const saved = () => {
	try {
		const c = JSON.parse(localStorage.getItem(KEY));
		if (valid(c)) return c;
	} catch { /* nothing stored, or storage is switched off */ }
	return { code: 'MYR', rate: 1 };
};
export const currency = saved();
const foreign = currency.code !== 'MYR';
export const unit = foreign ? currency.code : 'RM';
export const toLocal = (myr) => Math.round(myr * currency.rate * 100) / 100;
/** A typed amount as ringgit text. Text that is not an amount is passed on, so the checks still refuse it. */
export const toMyr = (text) => (!foreign || !/^\d+(\.\d{1,2})?$/.test(String(text).trim())
	? String(text) : (Number(text) / currency.rate).toFixed(2));
// A converted amount with cents always shows both digits, so 4.6 reads as 4.60.
export const amountText = (myr) => {
	const n = toLocal(myr);
	return `${unit} ${n.toLocaleString('en-MY', { minimumFractionDigits: foreign && !Number.isInteger(n) ? 2 : 0, maximumFractionDigits: 2 })}`;
};

/** Saves the choice. The page is reloaded afterwards, so every amount is drawn again. */
export function setCurrency(code, rate) {
	const choice = { code, rate: code === 'MYR' ? 1 : rate };
	if (!valid(choice)) return false;
	try { localStorage.setItem(KEY, JSON.stringify(choice)); } catch { return false; }
	return true;
}

// Amounts and Malaysian payment names written into the page itself.
const WORDS = [
	[/RM ?(\d[\d,]*(?:\.\d+)?)/g, (_, n) => amountText(Number(n.replaceAll(',', '')))],
	[/\(RM\)/g, `(${currency.code})`], [/(in|per) ringgit/g, `$1 ${currency.code}`],
	[/DuitNow QR or e-wallet/g, 'QR or e-wallet'], [/FPX online banking/g, 'Bank transfer'],
	[/Malaysian card/g, 'Card'], [/DuitNow QR/g, 'payment QR'],
];
export function localise(root) {
	if (!foreign) return;
	const texts = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
	for (let node = texts.nextNode(); node; node = texts.nextNode()) {
		const next = WORDS.reduce((t, [from, to]) => t.replace(from, to), node.data);
		if (next !== node.data) node.data = next;
	}
}
