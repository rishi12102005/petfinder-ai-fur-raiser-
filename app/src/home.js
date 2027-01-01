// The start page: one gift, stated as days of food at the current price, and the menu used on phones.
import { amountText, currency } from './currency.js';
import { feeOn } from './fundraising.js';
import { kibbleBowl } from './motion.js';

/** Whole days of food a gift buys after the payment fee, leaving any sponsor match out. */
export function daysFed(amountRm, foodPerMonthRm) {
	const netSen = amountRm * 100 - feeOn(amountRm * 100, 'wallet');
	return foodPerMonthRm > 0 ? Math.round(netSen / (foodPerMonthRm * 100 / 30)) : 0;
}

export function initHome(costs) {
	const $ = (id) => document.getElementById(id);
	const chips = [...document.querySelectorAll('[data-gift]')];
	const pets = [...document.querySelectorAll('[data-who]')];
	let amount = 20, pet = 'max';
	const bowl = kibbleBowl($('gift-bowl'));

	function refresh() {
		const max = pet === 'max', name = max ? 'Max' : 'Mochi’s kittens';
		const days = daysFed(amount, max ? costs.foodDogMonth : costs.foodCatMonth * 3);
		$('home-title').textContent = days > 0
			? `${amountText(amount)} feeds ${name} for about ${days} ${days === 1 ? 'day' : 'days'}`
			: `Help feed ${name} with ${amountText(amount)}`;
		bowl.fill(days * 3);
		document.querySelector('.home-lede').textContent = max
			? 'Max has a sore leg and may wait over a month for a home. Help his rescuer plan for meals while he waits.'
			: 'Three rescued kittens need food and first shots. Help their rescuer plan meals while they wait.';
		for (const b of pets) b.setAttribute('aria-pressed', String(b.dataset.who === pet));
		$('door-help').textContent = `Preview ${currency.code === 'MYR' ? 'a' : 'the'} ${amountText(amount)} gift`;
		// The still picture follows the chosen pet; it is what shows while, or where, there is no 3D.
		const figure = document.querySelector('.home-pet'), picture = figure.querySelector('img');
		Object.assign(picture, max
			? { src: './assets/max.webp', alt: 'Max, a golden senior dog in a star-stitched green scarf' }
			: { src: './assets/mochi.webp', alt: 'Mochi’s three black and white kittens' });
		if (!figure.classList.contains('has3d')) {
			figure.querySelector('figcaption').textContent = `${max ? 'Max is made up. His' : 'The kittens are made up. Their'} picture is drawn by this app.`;
		}
		for (const chip of chips) chip.setAttribute('aria-pressed', String(Number(chip.dataset.gift) === amount));
	}
	for (const chip of chips) chip.addEventListener('click', () => { amount = Number(chip.dataset.gift); refresh(); });

	for (const b of pets) {
		b.addEventListener('click', () => {
			if (pet === b.dataset.who) return;
			pet = b.dataset.who;
			refresh();
			document.dispatchEvent(new CustomEvent('homepet', { detail: pet }));
		});
	}

	const toggle = $('menu-toggle');
	const nav = $('view-nav');
	const setMenu = (open) => {
		nav.classList.toggle('open', open);
		toggle.setAttribute('aria-expanded', String(open));
	};
	document.addEventListener('homeplain', refresh);
	toggle.addEventListener('click', () => setMenu(!nav.classList.contains('open')));
	nav.addEventListener('click', () => setMenu(false));
	document.addEventListener('keydown', (e) => {
		if (e.key === 'Escape' && nav.classList.contains('open')) { setMenu(false); toggle.focus(); }
	});
	document.addEventListener('click', (e) => { if (!nav.contains(e.target) && e.target !== toggle) setMenu(false); });

	refresh();
	return { refresh, amount: () => amount, preset: () => (pet === 'max' ? 'preset-senior-dog' : 'preset-kitten-litter') };
}
