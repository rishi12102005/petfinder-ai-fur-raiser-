/**
 * Money drawn to scale: one pot on the left splits into a strand for each destination.
 * Widths are proportional to the amounts, so a very small fee stays very small.
 */
import { moving, spring } from './motion.js';

const NS = 'http://www.w3.org/2000/svg';
const ROW = 58;
const POT = 14;

export function strandLayout(total, parts, height) {
	let at = 0;
	return parts.map((part) => {
		const width = total > 0 ? (Math.max(0, part.value) / total) * height : 0;
		const strand = { ...part, at, width };
		at += width;
		return strand;
	});
}

function node(tag, attrs, text) {
	const el = document.createElementNS(NS, tag);
	for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
	if (text !== undefined) el.textContent = text;
	return el;
}

/**
 * parts: [{ label, value, note, kind: 'care' | 'fee' | 'server' | 'left', fill? }].
 * `fill` (0 to 1) draws a food bowl at the end of the strand, filled that far.
 */
export function drawRibbon(box, total, parts) {
	const before = box.ribbon?.parts;
	const width = box.clientWidth;
	box.ribbon = { total, parts, width };
	box.stop?.();
	// A redraw springs each strand and bowl from where its namesake was.
	if (!moving() || !parts.length || !width || !before?.length || before === parts) return paint(box, total, parts);
	box.stop = spring((t) => paint(box, total, parts.map((part, i) => {
		const row = before.findIndex((p) => p.label === part.label);
		const old = before[row] ?? { value: 0, fill: 0 };
		const mix = (a, b) => a + (b - a) * t;
		return {
			...part, value: Math.max(0, mix(old.value, part.value)), row: mix(row < 0 ? i : row, i),
			...(part.fill !== undefined && { fill: mix(old.fill ?? 0, part.fill) })
		};
	})));
}

function paint(box, total, parts) {
	const width = box.clientWidth;
	if (!width || !parts.length || !(total > 0)) {
		box.replaceChildren();
		return;
	}
	const height = parts.length * ROW;
	// Bowls and amounts need more room beside the strands than a bare label does.
	const end = Math.max(60, width - (parts.some((p) => p.fill !== undefined) ? 196 : 120));
	const potHeight = ROW - 16; // so the widest strand still fits its own row
	const potTop = (height - potHeight) / 2;
	const svg = node('svg', { width, height, viewBox: `0 0 ${width} ${height}`, focusable: 'false' });
	svg.append(node('rect', { x: 0, y: potTop, width: POT, height: potHeight, rx: 4, class: 'pot' }));
	strandLayout(total, parts, potHeight).forEach((s, i) => {
		const from = potTop + s.at;
		const to = (s.row ?? i) * ROW + ROW / 2;
		const mid = (POT + end) / 2;
		// A filled band, the same thickness at both ends. An unfunded pet gets a dashed line.
		const curve = (a, b) => `M${POT} ${a}C${mid} ${a} ${mid} ${b} ${end} ${b}`;
		const d = s.width > 0
			? `${curve(from, to - s.width / 2)}v${s.width}C${mid} ${to + s.width / 2} ${mid} ${from + s.width} ${POT} ${from + s.width}Z`
			: curve(from, to);
		svg.append(node('path', { d, class: s.width > 0 ? `strand ${s.kind}` : 'strand none' }));
		let textAt = end + 10;
		if (s.fill !== undefined) {
			const level = Math.max(s.value > 0 ? 3 : 0, Math.min(1, s.fill) * 18);
			const bowl = `M${end + 4} ${to - 9}h34l-5 16a4 4 0 0 1-4 3h-16a4 4 0 0 1-4-3Z`;
			const clip = node('clipPath', { id: `${box.id}-bowl-${i}` });
			clip.append(node('path', { d: bowl }));
			svg.append(clip,
				node('rect', { x: end + 4, y: to + 10 - level, width: 34, height: level, class: 'food', 'clip-path': `url(#${box.id}-bowl-${i})` }),
				node('path', { d: bowl, class: 'bowl' }));
			textAt = end + 48;
		}
		svg.append(node('text', { x: textAt, y: to - 3, class: 'label' }, s.label),
			node('text', { x: textAt, y: to + 14, class: 'note' }, s.note));
	});
	box.replaceChildren(svg);
}

export function watchRibbons(boxes) {
	let raf = 0;
	const pending = new Set();
	const seen = new ResizeObserver((entries) => {
		for (const { target } of entries) pending.add(target);
		if (raf) return;
		raf = requestAnimationFrame(() => {
			raf = 0;
			// Width only: a new row count changes the height, and redrawing then would cut the pour short.
			for (const target of pending) {
				if (target.ribbon && target.clientWidth !== target.ribbon.width) drawRibbon(target, target.ribbon.total, target.ribbon.parts);
			}
			pending.clear();
		});
	});
	for (const box of boxes) if (box) seen.observe(box);
}

export function drawVisitors(svg, photoPct, givePct) {
	const checks = Math.round(photoPct);
	const gives = givePct > 0 ? Math.max(1, Math.round(givePct)) : 0;
	svg.replaceChildren(...Array.from({ length: 100 }, (_, i) => node('circle', {
		cx: (i % 20) * 16 + 8, cy: Math.floor(i / 20) * 16 + 8, r: 5.5,
		class: `${i < gives ? 'gives' : ''} ${i >= 100 - checks ? 'checks' : ''}`.trim()
	})));
}
