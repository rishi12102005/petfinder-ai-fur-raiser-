// Page physics: a spring, kibble falling into a bowl, and rows that slide to their new place.
// Money text is always final at once; only the pictures move.
export const moving = () => document.documentElement.dataset.motion === 'on';

/** Calls draw(t) as t springs from 0 to 1, overshooting a little. Draws the end at once when still. */
export function spring(draw) {
	let x = 0, v = 0, last, raf;
	const step = (now) => {
		for (let left = Math.min(0.05, (now - (last ?? now - 16)) / 1000); left > 0; left -= 0.004) {
			v += (170 * (1 - x) - 17 * v) * 0.004;
			x += v * 0.004;
		}
		last = now;
		if (!moving() || (Math.abs(1 - x) < 0.001 && Math.abs(v) < 0.02)) return draw(1);
		draw(x);
		raf = requestAnimationFrame(step);
	};
	if (moving()) raf = requestAnimationFrame(step);
	else draw(1);
	return () => cancelAnimationFrame(raf);
}

const R = 6.5, W = 220, H = 76, FLOOR = H - 9, COLOURS = ['#a85a22', '#c9772f', '#8f4a1c'];
/** Half the inside width of the bowl at height y: the walls lean outwards. */
const half = (y) => 62 + (FLOOR - y) * 0.45;

/** A bowl on a canvas. fill(n) drops or removes pieces until there are n. */
export function kibbleBowl(canvas) {
	const g = canvas.getContext('2d');
	const scale = Math.min(2, devicePixelRatio || 1);
	canvas.width = W * scale;
	canvas.height = H * scale;
	g.scale(scale, scale);
	let bits = [], raf = 0, calm = 0;

	// Where pieces lie when nothing moves: rows from the floor up.
	function stacked(n) {
		const out = [];
		for (let y = FLOOR - R; out.length < n; y -= R * 1.75) {
			const room = Math.floor((half(y) - R) / R);
			for (let i = 0; i <= room && out.length < n; i++) {
				const x = W / 2 + (i - room / 2) * R * 2;
				out.push({ x, y, px: x, py: y });
			}
		}
		return out;
	}

	function draw() {
		g.clearRect(0, 0, W, H);
		bits.forEach((b, i) => {
			g.fillStyle = COLOURS[i % 3];
			g.beginPath();
			g.arc(b.x, b.y, R, 0, 7);
			g.fill();
		});
		g.strokeStyle = getComputedStyle(canvas).color;
		g.lineWidth = 5;
		g.lineJoin = 'round';
		g.beginPath();
		g.moveTo(W / 2 - half(26), 26);
		g.lineTo(W / 2 - half(FLOOR) - 3, FLOOR + 3);
		g.lineTo(W / 2 + half(FLOOR) + 3, FLOOR + 3);
		g.lineTo(W / 2 + half(26), 26);
		g.stroke();
	}

	// Gravity, then collisions.
	function step() {
		let most = 0;
		for (let sub = 0; sub < 2; sub++) {
			for (const b of bits) {
				const vx = (b.x - b.px) * 0.98, vy = (b.y - b.py) * 0.98;
				b.px = b.x;
				b.py = b.y;
				b.x += vx;
				b.y += vy + 0.17;
			}
			for (let pass = 0; pass < 3; pass++) {
				for (let i = 0; i < bits.length; i++) {
					const a = bits[i];
					for (let j = i + 1; j < bits.length; j++) {
						const b = bits[j], dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy);
						if (!d || d >= R * 2) continue;
						const push = (R * 2 - d) / d / 2;
						a.x -= dx * push; a.y -= dy * push;
						b.x += dx * push; b.y += dy * push;
					}
					const wall = half(a.y) - R;
					a.x = Math.min(W / 2 + wall, Math.max(W / 2 - wall, a.x));
					if (a.y > FLOOR - R) {
						a.y = FLOOR - R;
						a.px += (a.x - a.px) * 0.3; // friction on the floor
					}
				}
			}
			for (const b of bits) most = Math.max(most, Math.abs(b.x - b.px) + Math.abs(b.y - b.py));
		}
		calm = most < 0.25 ? calm + 1 : 0;
	}

	let frames = 0;
	function frame() {
		if (!moving()) bits = stacked(bits.length);
		else step();
		draw();
		raf = moving() && calm < 12 && ++frames < 240 ? requestAnimationFrame(frame) : 0;
	}

	return {
		fill(n) {
			n = Math.min(36, Math.max(0, n));
			canvas.dataset.pieces = n;
			if (!moving()) bits = stacked(n);
			else {
				bits.length = Math.min(bits.length, n);
				for (let i = bits.length; i < n; i++) {
					const x = W / 2 + ((i * 37) % 70) - 35, y = -R - (i % 12) * R * 2.2;
					bits.push({ x, y, px: x, py: y });
				}
			}
			calm = frames = 0;
			if (!raf) frame();
		}
	};
}

/** A few pieces fall from above onto an element, bounce once and fade. */
export function shower(target) {
	if (!moving()) return;
	const box = target.getBoundingClientRect();
	for (let i = 0; i < 18; i++) {
		const bit = document.createElement('i');
		bit.className = 'kib';
		bit.setAttribute('aria-hidden', 'true');
		document.body.append(bit);
		const x = box.left + (box.width * (i + 0.5)) / 18, land = box.top - 6;
		const drift = ((i * 53) % 40) - 20, at = (px, py) => `translate(${px}px, ${py}px) rotate(${px * 3}deg)`;
		bit.animate([
			{ transform: at(x - drift, land - 170), easing: 'cubic-bezier(.5,0,1,.5)' },
			{ transform: at(x, land), offset: 0.55, easing: 'cubic-bezier(0,.5,.5,1)' },
			{ transform: at(x + drift / 2, land - 28), offset: 0.72, easing: 'cubic-bezier(.5,0,1,.5)' },
			{ transform: at(x + drift, land), opacity: 1, offset: 0.9 },
			{ transform: at(x + drift, land), opacity: 0 }
		], { duration: 900, delay: (i % 6) * 60, fill: 'backwards' }).onfinish = () => bit.remove();
	}
}

/** Run `change`, then slide each child of `box` from where its namesake was. */
export function reorder(box, key, change) {
	const was = new Map([...box.children].map((el) => [el.dataset[key], el.getBoundingClientRect().top]));
	change();
	if (!moving()) return;
	for (const el of box.children) {
		const from = was.get(el.dataset[key]);
		const by = from === undefined ? 0 : from - el.getBoundingClientRect().top;
		if (by) el.animate([{ transform: `translateY(${by}px)` }, { transform: 'none' }], { duration: 650, easing: 'cubic-bezier(.3,1.4,.5,1)' });
	}
}
