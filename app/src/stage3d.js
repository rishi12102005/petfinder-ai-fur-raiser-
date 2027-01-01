import { renderer, place, mul, GLOSS } from './sculpt.js?v=9';
import { dogParts, FLOOR, PLAIN } from './dog.js?v=9';
import { fitStanding, sizeScale } from './stand.js?v=9';
import { catParts } from './cat.js?v=9';

const $ = (id) => document.getElementById(id);
let userPaused = false, limited = false, unasked = false, asked = false;
try {
	const saved = localStorage.getItem('fur-raiser-paused');
	userPaused = saved === 'yes';
	unasked = saved === null;
	limited = localStorage.getItem('fur-raiser-graphics') === 'limited';
} catch {
	unasked = true;
}
// Still until a first-time visitor has answered; after that only “Keep still” or “No” stops the pets.
const isStill = () => userPaused || unasked;
const stillReason = (whoMove) => `Animation paused. Press “${whoMove}” to resume.`;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lite = matchMedia('(pointer: coarse), (max-width: 760px)').matches;
const REST = { headX: 0.02, headY: 0, headZ: -0.13, lid: 0, jaw: 0.68, ear: 0, wag: 0, paw: 0, lean: 0, hop: 0, wave: 0 };
const CAT_REST = { ...REST, headZ: -0.09, jaw: 0 };

const ACTIONS = {
	pet: [2.6, 'Max closes his eyes and leans into your hand.', (t) => ({ lid: 1, headZ: -0.3, headX: -0.12, ear: -0.5, jaw: 0.6, lean: 0.65, hop: Math.sin(t * 4.5) * 0.02, wag: Math.sin(t * 16) * 0.6 })],
	boop: [1.3, 'Boop. Max scrunches his nose.', (t) => ({ lid: t < 0.45 ? 0.52 : 0, headX: t < 0.45 ? -0.3 : 0.02, jaw: t < 0.55 ? 0.05 : 0.72, ear: 0.9, headZ: 0.14, hop: t < 0.35 ? Math.sin(t / 0.35 * Math.PI) * 0.07 : 0 })],
	paw: [2.8, 'Max gives you his paw.', (t) => ({ paw: t < 2.3 ? 1 : 0, wave: t < 2.2 ? Math.sin(t * 7.5) : 0, headZ: 0.22, ear: 0.45, jaw: 0.68, wag: Math.sin(t * 10) * 0.36 })],
	ball: [4.8, 'Max watches the ball and catches it.', (t) => (t < 1.4
		? { headY: -0.5 * (1 - clamp((t - 0.5) / 0.9, 0, 1)), headX: t < 0.6 ? 0.3 : -0.08, jaw: 0.9, ear: 1, hop: t > 0.9 ? Math.sin((t - 0.9) * Math.PI * 2) * 0.08 : 0, wag: Math.sin(t * 15) * 0.55, headZ: -0.05 }
		: { jaw: 0.62, ear: 0.25, headX: t < 1.8 ? 0.2 : 0.02, wag: Math.sin(t * 15) * 0.55, headZ: t > 1.8 ? -0.24 : -0.05 })],
	eat: [4, 'Max sees his dinner and licks his lips.', (t) => (t < 1.1 ? { headX: 0.15, headY: 0.35, ear: 0.6, jaw: 0.7, wag: Math.sin(t * 12) * 0.5 }
		: { headX: 0.4, headY: 0.5, headZ: 0.14, lean: 0.8, ear: 0.3, jaw: 0.35 + Math.abs(Math.sin(t * 8)) * 0.6, wag: Math.sin(t * 16) * 0.65 })],
	happy: [2.8, 'Max is delighted.', (t) => ({ lid: 0.85, jaw: 0.95, ear: 0.7, headZ: Math.sin(t * 6) * 0.22, paw: Math.max(0, Math.sin(t * 5.5)) * 0.45, wave: Math.sin(t * 10) * 0.5, hop: Math.abs(Math.sin(t * 7)) * 0.11, wag: Math.sin(t * 20) * 0.75 })],
};

let views = [];
let queued = 0, lost = false;
const request = () => { if (!queued && !lost) queued = requestAnimationFrame(frame); };
const photoBusy = () => { const el = $('photo-busy'); return !!el && !el.classList.contains('hidden'); };

let maker, idle = 0, things;
const made = new Map();
function petMeshes(look) {
	const id = JSON.stringify(look);
	if (made.has(id)) return made.get(id).meshes;
	if (!maker) {
		maker = new Worker(new URL('./meshWorker.js?v=9', import.meta.url), { type: 'module' });
		maker.addEventListener('message', ({ data }) => {
			const entry = made.get(data.id);
			if (lost || !entry) return;
			entry.ready = true;
			entry.done(data.meshes);
			const spare = [...made].filter(([, e]) => e.ready && !e.keep);
			spare.slice(0, -12).forEach(([key]) => made.delete(key));
			if ([...made.values()].every((e) => e.ready)) idle = setTimeout(() => { maker?.terminate(); maker = null; }, 30000);
		});
		maker.addEventListener('error', giveUp);
		maker.addEventListener('messageerror', giveUp);
	}
	clearTimeout(idle);
	let done;
	const meshes = new Promise((resolve) => { done = resolve; });
	made.set(id, { meshes, done, keep: !!look.props });
	maker.postMessage({ id, look, thin: lite ? 0.55 : 1 });
	return meshes;
}

const MAX = { max: true, health: 3 };

// One 3D context draws for every stage, so its shaders are compiled once, on the start page.
let gpu;
// Changing its size stalls the page for a quarter of a second, so it starts large and stays.
const screen = Object.assign(document.createElement('canvas'), { width: 1536, height: 1536 });
function share() {
	screen.addEventListener('webglcontextlost', giveUp);
	return renderer(screen);
}

function stage(host, { label, camera, scene, say, lines = (name) => ACTIONS[name][1] }) {
	const canvas = Object.assign(document.createElement('canvas'), { className: 'stage3d' });
	const r = gpu ??= share();
	canvas.setAttribute('role', 'img');
	canvas.setAttribute('aria-label', label);
	if (!r) return null;
	const out = canvas.getContext('2d');
	host.append(canvas);
	const view = {
		canvas, out, r, camera, scene, say, rest: REST, goal: camera.yaw, yaw: camera.yaw, pitchGoal: camera.pitch, pitch: camera.pitch, zoomGoal: 1, zoom: 1, pose: { ...REST }, look: [0, 0],
		action: null, since: 0, clock: 0, last: 0, seen: true, dirty: true, ready: false, layers: lite ? 6 : 10, coarse: false, slow: 0, frames: 0, touch: {}, map: null,
	};
	view.wake = () => { view.dirty = true; request(); };
	view.act = (name) => {
		view.action = isStill() && view.action === name && name !== 'eat' && name !== 'happy' ? null : name;
		view.since = view.clock;
		canvas.dataset.mood = view.action || 'rest';
		if (view.say) view.say.textContent = view.action ? lines(name) : view.say.dataset.rest;
		view.wake();
	};
	canvas.dataset.mood = 'rest';

	const hit = (e) => {
		if (!view.map) return null;
		const box = canvas.getBoundingClientRect(), m = view.map;
		const x = (e.clientX - box.left) / box.width * 2 - 1, y = 1 - (e.clientY - box.top) / box.height * 2;
		let best = null, score = 1;
		for (const [name, [point, radius]] of Object.entries(view.touch)) {
			const [cx, cy, , cw] = [0, 1, 2, 3].map((i) => m[i] * point[0] + m[4 + i] * point[1] + m[8 + i] * point[2] + m[12 + i]);
			const size = radius / (cw * Math.tan(view.half));
			let d = Math.hypot((x - cx / cw) * box.width / box.height, y - cy / cw) / size;
			if (name.startsWith('nose') && d < 1) d *= 0.4; // the nose wins over the head around it
			if (d < score) { best = name.replace(/\d/, ''); score = d; }
		}
		return best;
	};
	let drag = null, stroke = 0, previous = null;
	canvas.addEventListener('pointerdown', (e) => {
		drag = { x: e.clientX, y: e.clientY, yaw: view.goal, pitch: view.pitchGoal, moved: 0, part: hit(e) };
		canvas.setPointerCapture(e.pointerId);
	});
	canvas.addEventListener('pointermove', (e) => {
		const box = canvas.getBoundingClientRect();
		view.look = [clamp((e.clientX - box.left) / box.width * 2 - 1, -1, 1), clamp((e.clientY - box.top) / box.height * 2 - 1, -1, 1)];
		const part = hit(e);
		canvas.style.cursor = drag && drag.moved > 4 ? 'grabbing' : part ? 'pointer' : drag ? 'grabbing' : 'grab';
		if (drag) {
			drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.x, e.clientY - drag.y));
			if (drag.moved > 4) {
				// Full 360-degree horizontal orbit + vertical pitch adjustment.
				view.goal = drag.yaw - (e.clientX - drag.x) / box.width * 4.2;
				view.pitchGoal = clamp(drag.pitch + (e.clientY - drag.y) / box.height * 1.6, -0.22, 0.85);
			}
		} else if (part === 'head' && previous) {
			stroke += Math.hypot(e.clientX - previous[0], e.clientY - previous[1]);
			if (stroke > 110 && !view.action) { stroke = 0; view.act('pet'); }
		} else {
			stroke *= 0.6;
		}
		previous = [e.clientX, e.clientY];
		view.wake();
	});
	canvas.addEventListener('pointerup', () => {
		if (drag && drag.moved <= 4 && drag.part) view.act({ nose: 'boop', head: 'pet', paw: 'paw', other: 'paw' }[drag.part]);
		drag = null;
	});
	canvas.addEventListener('pointercancel', () => { drag = null; });
	const onWheel = (e) => {
		if (!view.ready || !host.classList.contains('has3d')) return;
		if (e.target.closest?.('button')) return;
		e.preventDefault();
		e.stopPropagation();
		const factor = Math.exp(-clamp(e.deltaY, -320, 320) * 0.0022);
		view.zoomGoal = clamp(view.zoomGoal * factor, 0.48, 2.4);
		view.zoom = view.zoom + (view.zoomGoal - view.zoom) * 0.65;
		view.wake();
	};
	host.addEventListener('wheel', onWheel, { passive: false, capture: true });
	canvas.addEventListener('dblclick', () => {
		view.goal = view.camera.yaw;
		view.pitchGoal = view.camera.pitch;
		view.zoomGoal = 1;
		view.wake();
	});
	canvas.addEventListener('pointerleave', (e) => {
		previous = null;
		// On the start page the page around the picture takes over following the pointer.
		if (!host.classList.contains('home-pet') || e.pointerType !== 'mouse') { view.look = [0, 0]; view.wake(); }
	});

	new IntersectionObserver((entries) => {
		view.seen = entries.at(-1).isIntersecting;
		if (view.seen) { view.wake(); return; }
		if (view.meshes) r.free(Object.values(view.meshes));
		canvas.width = canvas.height = 1;
	}, { rootMargin: '800px 0px' }).observe(canvas);
	let roFrame = 0;
	new ResizeObserver(() => {
		if (roFrame) return;
		roFrame = requestAnimationFrame(() => { roFrame = 0; view.wake(); });
	}).observe(canvas);
	views.push(view);
	return view;
}

function giveUp() {
	if (lost) return;
	lost = true;
	clearTimeout(idle);
	maker?.terminate();
	maker = null;
	for (const entry of made.values()) if (!entry.ready) entry.done(null);
	made.clear();
	things = null;
	for (const view of views) view.r.free();
	views = [];
	const caption = document.querySelector('.home-pet figcaption');
	if (caption?.dataset.still) caption.textContent = caption.dataset.still;
	document.querySelectorAll('.stage3d, .playbar, .playsay, .letmove').forEach((el) => el.remove());
	document.querySelectorAll('.has3d, .home-pet.waiting').forEach((el) => el.classList.remove('has3d', 'waiting'));
	document.dispatchEvent(new Event('homeplain'));
}

function paint(view, now) {
	const { canvas, camera } = view;
	const step = Math.min(0.05, (now - (view.last || now)) / 1000);
	view.last = now;
	view.clock += step;
	const still = isStill();
	const dpr = devicePixelRatio || 1;
	const ratio = view.coarse || limited ? 1 : lite ? Math.min(dpr, 2) : clamp(dpr, 2, 2.5);
	const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
	if (!w || !h) return;
	if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

	let t = view.clock - view.since;
	if (view.action && !still && t > ACTIONS[view.action][0]) {
		view.action = null;
		canvas.dataset.mood = 'rest';
		if (view.say) view.say.textContent = view.say.dataset.rest;
	}
	if (still) t = 1.3;
	const cat = view.rest === CAT_REST;
	const goal = { ...view.rest, ...(view.action ? ACTIONS[view.action][2](t) : {}) };
	if (cat && view.action) goal.jaw = Math.max(0, goal.jaw - 0.55);
	if (!view.action) {
		const [lookX, lookY] = still ? [0, 0] : view.look;
		goal.headY = lookX * 0.42;
		goal.headX = 0.02 + lookY * 0.2;
		goal.jaw = view.rest.jaw + (still || cat ? 0 : Math.sin(view.clock * 2.6) * 0.05);
		goal.wag = still ? 0 : Math.sin(view.clock * (cat ? 1.45 : 3.4)) * (cat ? 0.48 : 0.16);
		goal.ear = still ? 0 : (Math.sin(view.clock * 1.35) > 0.94 ? 0.24 : 0);
		if (!still && view.clock % 4.3 < 0.13) goal.lid = 1;
	}
	const pose = view.pose;
	for (const key of Object.keys(goal)) {
		const quick = key === 'wag' ? 30 : key === 'lid' ? 24 : 8;
		pose[key] = still ? goal[key] : pose[key] + (goal[key] - pose[key]) * Math.min(1, step * quick);
	}
	// The tail's tip follows its root a moment later.
	pose.sway = still ? pose.wag : (pose.sway || 0) + (pose.wag - (pose.sway || 0)) * Math.min(1, step * 9);
	pose.lag = pose.wag - pose.sway;
	pose.breath = still ? 0 : Math.sin(view.clock * 2.1) * 0.008;
	view.yaw = still ? view.goal : view.yaw + (view.goal - view.yaw) * Math.min(1, step * 7);
	// A light, slow breeze that only the fur feels.
	const wind = still ? [0, 0, 0, 0] : [0.16 + 0.06 * Math.sin(view.clock * 0.6), 0, 0.05, view.clock];
	view.pitch = still ? view.pitchGoal : view.pitch + (view.pitchGoal - view.pitch) * Math.min(1, step * 7);
	view.zoom = still ? view.zoomGoal : view.zoom + (view.zoomGoal - view.zoom) * Math.min(1, step * 8);

	const flat = camera.distance * Math.cos(view.pitch);
	const eye = [
		camera.target[0] + flat * Math.sin(view.yaw),
		camera.target[1] + camera.distance * Math.sin(view.pitch),
		camera.target[2] + flat * Math.cos(view.yaw),
	];
	view.half = (camera.half / view.zoom) * Math.max(1, camera.aspect * h / w);
	const { list, touch } = view.scene(view, pose, t);
	if (things?.floor) list.unshift({ mesh: things.floor, m: place(), mode: FLOOR });
	if (w > screen.width || h > screen.height) { screen.width = Math.max(w, screen.width); screen.height = Math.max(h, screen.height); }
	view.r.draw(list, { eye, target: camera.target, half: view.half }, { layers: limited ? 5 : view.layers, tint: camera.tint, width: w, height: h, wind });
	view.out.clearRect(0, 0, w, h);
	view.out.drawImage(screen, 0, screen.height - h, w, h, 0, 0, w, h); // the picture is in its bottom corner
	view.touch = touch;
	view.map = projection(view.half, w / h, eye, camera.target);
	canvas.dataset.drawn = String(Number(canvas.dataset.drawn || 0) + 1);
	canvas.dataset.layers = limited ? 5 : view.layers;
	canvas.dataset.parts = Object.entries(touch).map(([name, [p]]) => {
		const [cx, cy, , cw] = [0, 1, 2, 3].map((i) => view.map[i] * p[0] + view.map[4 + i] * p[1] + view.map[8 + i] * p[2] + view.map[12 + i]);
		return `${name}:${((cx / cw + 1) / 2).toFixed(3)},${((1 - cy / cw) / 2).toFixed(3)}`;
	}).join(' ');
	canvas.dataset.yaw = view.yaw.toFixed(2);
	canvas.dataset.zoom = view.zoom.toFixed(2);
}

function projection(half, aspect, eye, target) {
	const unit = (v) => { const l = Math.hypot(...v); return v.map((c) => c / l); };
	const z = unit(eye.map((v, i) => v - target[i])), x = unit([z[2], 0, -z[0]]);
	const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
	const dot = (a) => -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
	const view = new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, dot(x), dot(y), dot(z), 1]);
	const f = 1 / Math.tan(half);
	return mul(new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, -1, -1, 0, 0, -2, 0]), view);
}

function frame(now) {
	queued = 0;
	if (document.hidden || photoBusy()) return;
	let again = false;
	for (const view of views) {
		if (!view.ready || !view.meshes || !view.seen || (isStill() && !view.dirty)) continue;
		view.dirty = false;
		const gap = view.stamp ? now - view.stamp : 0;
		view.stamp = now;
		if (gap && gap < 500 && !view.coarse && view.clock > 2) {
			view.slow += gap;
			if (++view.frames === 40) {
				if (view.slow / 40 > 26) { view.coarse = true; view.layers = 5; }
				view.slow = view.frames = 0;
			}
		}
		paint(view, now);
		again ||= !isStill();
	}
	if (again) request();
}

const put = (list, mesh, m) => list.push({ mesh, m, mode: PLAIN });

const KITTENS = { cat: true, c1: 1, c2: 7, c3: 0, fur: 1, age: 2 };
const KITTEN_LINES = {
	pet: 'The kittens lean into your hand.', paw: 'The kittens offer their paws.', boop: 'Boop. The kittens scrunch up.',
	ball: 'The kittens watch the ball.', eat: 'The kittens see their dinner.', happy: 'The kittens are delighted.',
};
const HOME = {
	max: {
		look: MAX, pet: null, rest: REST,     camera: { target: [0.22, 1.36, 0], half: 0.19 }, bowl: [1.12, 0, 0.82], toy: [-1.25, 0.17, 0.75],
		label: 'Max, a golden senior dog in a green star scarf, sitting beside his food bowl',
		caption: 'Max is made up. Stroke his head, tap his paw or drag to walk around him.', hello: 'Say hello to Max.',
		buttons: ['Pet Max', 'Shake a paw', 'Throw the ball', 'Boop his nose'], move: 'Let Max move',
	},
	mochi: {
		look: KITTENS, pet: { cat: true, young: true, count: 3 }, rest: CAT_REST, camera: { target: [-0.04, 0.94, 0], half: 0.185 }, bowl: [0.68, 0, 1.38], toy: [-1.14, 0.17, 1.05],
		label: 'Mochi and two siblings, three kittens sitting beside a food bowl',
		caption: 'The kittens are made up. Stroke a head, tap a paw or drag to walk around them.', hello: 'Say hello to the kittens.',
		buttons: ['Pet them', 'Shake a paw', 'Throw the ball', 'Boop a nose'], move: 'Let them move',
	},
};

function bowlParts(list, pos, level, drop, isCat = false) {
	const p = things;
	list.push({ mesh: isCat ? p.catBowl : p.bowl, m: place(pos), mode: GLOSS });
	put(list, isCat ? p.fish : p.bone, place(pos));
	const count = Math.round(80 * level);
	let seed = 7;
	const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
	for (let i = 0; i < count; i++) {
		const a = random() * 6.283, r = 0.34 * Math.sqrt(random()), jitter = random();
		const rest = 0.13 + random() * 0.22 * level * Math.max(0, 1 - r * r * 6);
		const fall = Math.max(0, 1 - drop * 1.6 + jitter * 0.6);
		put(list, i % 3 === 0 ? p.kibbleDark : p.kibble, place([pos[0] + r * Math.sin(a), rest + fall * fall * 2.4, pos[2] + r * Math.cos(a)], [jitter * 2, a, jitter * 3]));
	}
}

const WARM = [0.96, 0.90, 0.82];

async function home() {
	const figure = document.querySelector('.home-pet');
	if (!figure) return;
	const gift = () => Number(document.querySelector('[data-gift][aria-pressed=true]')?.dataset.gift || 20);
	const bar = Object.assign(document.createElement('div'), { className: 'playbar' });
	bar.setAttribute('role', 'group');
	bar.setAttribute('aria-label', 'Play with Max');
	const say = Object.assign(document.createElement('p'), { className: 'playsay' });
	say.setAttribute('aria-live', 'polite');
	let poured = -9, who = 'max', turn = 0;
	const view = stage(figure, {
		label: HOME.max.label,
		lines: (name) => (who === 'max' ? ACTIONS[name][1] : KITTEN_LINES[name]),
		camera: { yaw: 0.22, pitch: 0.17, distance: 9.6, half: 0.19, aspect: 1.05, target: [0.22, 1.36, 0], tint: WARM },
		say,
		scene: (v, pose, t) => {
			const pet = HOME[who];
			const scene = pet.pet ? group(v, pose, t) : dogParts(v.meshes, pose, true);
			const level = { 10: 0.3, 20: 0.6, 50: 1 }[gift()];
			bowlParts(scene.list, pet.bowl, level, isStill() ? 1 : Math.min(1, v.clock - poured), Boolean(pet.pet?.cat));
			const toy = things.ball;
			const home = pet.toy, m = [scene.mouth[0], scene.mouth[1] - 0.04, scene.mouth[2] + 0.06];
			const k = v.action !== 'ball' ? 0 : t < 3.8 ? clamp((t - 0.5) / 0.9, 0, 1) : 1 - clamp((t - 3.8) / 0.8, 0, 1);
			const at = home.map((from, i) => from + (m[i] - from) * k);
			at[1] += Math.sin(k * Math.PI) * 1.1;
			put(scene.list, toy, place(at, [0.3 + k * 9, 0.6, 0]));
			return scene;
		},
	});
	if (!view) return;
	for (const [i, name] of ['pet', 'paw', 'ball', 'boop'].entries()) {
		const button = Object.assign(document.createElement('button'), { type: 'button', textContent: HOME.max.buttons[i] });
		button.dataset.act = name;
		button.addEventListener('click', () => view.act(name));
		bar.append(button);
	}
	const caption = figure.querySelector('figcaption');
	caption.dataset.still = caption.textContent;
	caption.textContent = HOME.max.caption;
	say.textContent = say.dataset.rest = HOME.max.hello;
	const move = Object.assign(document.createElement('button'), { type: 'button', className: 'letmove' });
	const offer = () => {
		move.hidden = false;
		move.textContent = isStill() ? HOME[who].move : 'Keep still';
		say.dataset.rest = isStill() ? stillReason(HOME[who].move) : HOME[who].hello;
		if (!view.action) say.textContent = say.dataset.rest;
	};
	move.addEventListener('click', toggleMove);
	document.addEventListener('petmove', () => { view.action = null; view.canvas.dataset.mood = 'rest'; offer(); });
	offer();
	figure.append(say, bar, move);
	figure.classList.add('has3d', 'waiting');
	const show = async () => {
		const pet = HOME[who], mine = ++turn;
		if (!view.ready) figure.classList.add('waiting');
		else figure.classList.add('rebuilding');
		const [meshes, extra] = await Promise.all([petMeshes(pet.look), petMeshes({ props: true })]);
		things = extra;
		if (lost || mine !== turn) return;
		if (view.meshes && view.meshes !== meshes) view.r.free(Object.values(view.meshes));
		Object.assign(view.camera, pet.camera);
		Object.assign(view, {
			meshes, pet: pet.pet, rest: pet.rest, pose: { ...pet.rest }, action: null, ready: true,
			goal: view.camera.yaw, yaw: view.camera.yaw, pitchGoal: view.camera.pitch, pitch: view.camera.pitch, zoomGoal: 1, zoom: 1,
		});
		view.canvas.dataset.mood = 'rest';
		view.canvas.dataset.pet = who;
		view.canvas.setAttribute('aria-label', pet.label);
		bar.setAttribute('aria-label', who === 'max' ? 'Play with Max' : 'Play with the kittens');
		[...bar.children].forEach((button, i) => { button.textContent = pet.buttons[i]; });
		caption.textContent = pet.caption;
		figure.classList.remove('waiting', 'rebuilding');
		offer();
		view.wake();
	};
	document.addEventListener('homepet', (e) => { who = e.detail; show(); });
	who = document.querySelector('[data-who][aria-pressed=true]')?.dataset.who || 'max';
	await show();
	if (lost) return;
	const page = figure.parentElement;
	page.addEventListener('pointermove', (e) => {
		if (e.pointerType !== 'mouse' || e.target === view.canvas) return;
		const box = view.canvas.getBoundingClientRect();
		view.look = [clamp((e.clientX - box.left - box.width / 2) / box.width, -1, 1), clamp((e.clientY - box.top - box.height / 2) / box.height, -1, 1)];
		view.wake();
	});
	page.addEventListener('pointerleave', () => { view.look = [0, 0]; view.wake(); });
	new MutationObserver((changes) => {
		if (!changes.some((c) => c.target.getAttribute('aria-pressed') === 'true')) return;
		poured = view.clock;
		view.act('eat');
	}).observe(document.querySelector('.amounts'), { subtree: true, attributeFilter: ['aria-pressed'] });
}

function setMotion(still, low) {
	userPaused = still;
	limited = low;
	unasked = false;
	try {
		localStorage.setItem('fur-raiser-paused', still ? 'yes' : 'no');
		localStorage.setItem('fur-raiser-graphics', low ? 'limited' : 'full');
	} catch {}
	document.dispatchEvent(new Event('petmove'));
	// Set here too: with storage blocked the listener above cannot read the choice back.
	document.documentElement.dataset.motion = still ? 'still' : 'on';
	views.forEach((v) => v.wake());
}
const toggleMove = () => setMotion(!isStill(), false);

// Asked each time the page opens. Escape keeps the last answer; with none, the pets stay still.
function ask() {
	const box = $('motion-ask');
	if (asked || !box) return;
	asked = true;
	box.addEventListener('close', () => { if (box.returnValue) setMotion(box.returnValue === 'no', box.returnValue === 'no'); });
	box.showModal();
}

const PET_LINES = {
	pet: (who, one) => `${who} ${one ? 'leans' : 'lean'} into your hand.`,
	paw: (who, one) => `${who} ${one ? 'offers' : 'offer'} a paw.`,
	boop: (who, one) => `Boop. ${who} ${one ? 'scrunches up' : 'scrunch up'}.`,
	happy: (who, one) => `${who} ${one ? 'is' : 'are'} delighted.`,
};

// Distinct coat warmth/tone shifts & fur seeds so siblings in a litter are never identical clones.
const SIBLING_SHADES = [
	[1.0, 1.0, 1.0],
	[1.08, 0.99, 0.91],
	[0.88, 0.92, 0.98],
	[1.04, 0.94, 0.96],
	[0.93, 1.03, 0.92],
];

function formation(count, standing) {
	if (standing) {
		if (count === 2) return [[-0.68, 0.16, 0, 0.86, 0.18], [0.76, -0.14, 1, 0.80, -0.18]];
		if (count === 3) return [[0, 0.42, 0, 0.78, 0.04], [-1.18, -0.26, 1, 0.72, 0.28], [1.18, -0.24, 2, 0.75, -0.24]];
		if (count === 4) return [[-0.62, 0.44, 0, 0.72, 0.14], [0.68, 0.36, 1, 0.69, -0.16], [-1.36, -0.34, 2, 0.66, 0.3], [1.34, -0.36, 3, 0.68, -0.28]];
		return [[0, 0.56, 0, 0.68, 0], [-0.92, 0.14, 1, 0.64, 0.2], [0.94, 0.12, 2, 0.65, -0.2], [-1.58, -0.44, 3, 0.61, 0.34], [1.56, -0.46, 4, 0.62, -0.32]];
	}
	if (count === 2) return [[-0.6, 0.1, 0, 0.82, 0.14], [0.68, -0.05, 1, 0.77, -0.16]];
	if (count === 3) return [[0, 0.32, 0, 0.75, 0], [-1.04, -0.26, 1, 0.69, 0.24], [1.04, -0.26, 2, 0.72, -0.22]];
	if (count === 4) return [[-0.56, 0.34, 0, 0.68, 0.12], [0.58, 0.3, 1, 0.65, -0.14], [-1.18, -0.32, 2, 0.62, 0.26], [1.18, -0.34, 3, 0.64, -0.25]];
	return [[0, 0.46, 0, 0.64, 0], [-0.84, 0.08, 1, 0.60, 0.18], [0.86, 0.06, 2, 0.61, -0.18], [-1.38, -0.42, 3, 0.57, 0.3], [1.38, -0.44, 4, 0.58, -0.28]];
}

function group(view, pose, t) {
	if (!view.pet || !view.meshes) return { list: [], touch: {}, mouth: [0, 1, 0] };
	const { cat, young, count, scarf, size = 2 } = view.pet;
	const one = (p) => (cat ? catParts(view.meshes, p, young, size) : dogParts(view.meshes, p, scarf, young, size));
	if (count === 1) return one(pose);
	const spots = formation(count, Boolean(view.meshes?.standing));
	const list = [], touch = {};
	let mouth;
	for (const [x, z, i, s, turn] of spots) {
		const lag = i && !isStill() ? Math.sin(view.clock * 1.7 + i * 2.1) * 0.08 : 0;
		const breath = i && !isStill() ? Math.sin(view.clock * 2.1 + i * 1.9) * 0.008 : pose.breath;
		const scene = one({
			...pose,
			breath,
			headZ: pose.headZ + (i % 2 === 1 ? 0.22 : i > 0 ? -0.14 : 0) + lag,
			headY: pose.headY - x * 0.16,
			headX: pose.headX + (i % 3 === 1 ? -0.06 : i % 3 === 2 ? 0.05 : 0),
			ear: pose.ear + (i % 2 === 1 ? 0.18 : i > 0 ? -0.14 : 0),
			wag: pose.wag * (i % 2 === 1 ? -0.85 : 0.78),
			lag: pose.lag * (i % 2 === 1 ? -0.85 : 0.78),
		});
		const at = place([x, 0, z], [0, turn, 0], [s, s, s]);
		const shade = SIBLING_SHADES[i % SIBLING_SHADES.length];
		const seed = i * 3.7;
		for (const item of scene.list) {
			const isFur = item.mode === 0 || item.mode === 5;
			list.push({ ...item, m: mul(at, item.m), shade: isFur ? shade : [1, 1, 1], seed: isFur ? seed : 0 });
		}
		mouth ??= [x + scene.mouth[0] * s, scene.mouth[1] * s, z + scene.mouth[2] * s];
		for (const [name, [p, r]] of Object.entries(scene.touch)) touch[name + (i || '')] = [[x + p[0] * s, p[1] * s, z + p[2] * s], r * s];
	}
	return { list, touch, mouth };
}

function frameFor(cat, young, count, size, meshes) {
	const ys = (young ? (cat ? 0.8 : 0.86) : (cat ? [0.92, 1, 1.07, 1.12] : [0.85, 1, 1.07, 1.12])[size - 1] ?? 1) * (meshes.tall ?? 1);
	if (count > 1) {
		const s = Math.max(1, ys);
		const wideBoost = count >= 4 ? 1.16 : count === 3 ? 1.06 : 1;
		return cat ? [1.05 * s, (count > 2 ? 0.172 : 0.158) * s * wideBoost] : [1.2 * s, (count > 2 ? 0.2 : 0.182) * s * wideBoost];
	}
	const pad = meshes.pointy ? 0.25 + Math.max(0, meshes.pointy - 1) * 0.9 : meshes.crown ? 0.1 : 0;
	const height = (cat ? 1.24 : 1.32) * ys + pad * 0.55;
	const half = (cat ? 0.148 : young ? 0.165 : 0.176) * Math.max(0.95, ys) + pad * 0.095;
	return [height, half];
}

// Points the camera at a new pet. A standing one is seen from further round, so its shape shows.
function aim(view, cat, young, count, size, meshes) {
	const yaw = meshes.frame ? (count > 1 ? 0.42 : 0.82) : 0.18;
	view.camera.yaw = view.goal = view.yaw = yaw;
	view.pitchGoal = view.pitch = view.camera.pitch;
	view.zoomGoal = view.zoom = 1;
	if (meshes.frame) {
		const scale = sizeScale(size);
		let pts = meshes.frame.map((p) => p.map((v, i) => v * scale[i]));
		if (count > 1) {
			const spots = formation(count, true);
			pts = spots.flatMap(([x, z, , s, turn]) => {
				const ct = Math.cos(turn), st = Math.sin(turn);
				return pts.map(([px, py, pz]) => [x + (px * ct + pz * st) * s, py * s, z + (-px * st + pz * ct) * s]);
			});
		}
		Object.assign(view.camera, fitStanding(pts, yaw, view.camera.distance));
	}
	else {
		let [height, half] = frameFor(cat, young, count, size, meshes);
		if (count === 1) {
			// Big heads and tall ears must stay inside the picture, as the camera sees them.
			const pose = { ...view.rest, breath: 0 };
			const scene = cat ? catParts(meshes, pose, young, size) : dogParts(meshes, pose, false, young, size);
			const { distance, pitch } = view.camera, cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
			for (const { mesh, m } of scene.list || scene) {
				if (!mesh?.pos || mesh.count) continue;
				for (let i = 0; i < mesh.pos.length; i += 9) {
					const [x, y, z] = [0, 1, 2].map((r) => m[r] * mesh.pos[i] + m[4 + r] * mesh.pos[i + 1] + m[8 + r] * mesh.pos[i + 2] + m[12 + r]);
					const near = x * sy + z * cy, up = (y - height) * cp - near * sp, depth = distance - (y - height) * sp - near * cp;
					// Fur stands out from the surface, hence the margin.
					half = Math.max(half, Math.atan(Math.abs(up) / depth * 1.12));
				}
			}
		}
		Object.assign(view.camera, { target: [0, height, 0], half });
	}
}

async function meet() {
	const photo = $('donor-pet-photo');
	const figure = photo?.closest('figure');
	if (!figure) return;
	const uploaded = () => !/assets\/(max|mochi|fictional-(dog|cat))\.webp$/.test(photo.getAttribute('src') || '');
	const say = Object.assign(document.createElement('p'), { className: 'playsay' });
	say.setAttribute('aria-live', 'polite');
	const bar = Object.assign(document.createElement('div'), { className: 'playbar' });
	bar.setAttribute('role', 'group');
	const move = Object.assign(document.createElement('button'), { type: 'button', className: 'letmove' });
	let view = null, turn = 0, drawn = '';
	const rest = () => {
		move.hidden = false;
		const whoMove = view?.pet?.count === 1 ? `Let ${view.pet.name} move` : 'Let them move';
		move.textContent = isStill() ? whoMove : 'Keep still';
		if (!view?.pet) return;
		say.dataset.rest = isStill() ? stillReason(whoMove) : `Say hello to ${view.pet.name === 'This pet' ? 'this pet' : view.pet.name}.`;
		if (!view.action) say.textContent = say.dataset.rest;
	};
	const sync = async () => {
		if (lost) return;
		const d = figure.dataset;
		if (uploaded() || !d.type) { turn++; drawn = ''; figure.classList.remove('has3d', 'rebuilding'); return; }
		const n = (v) => Number(v) || 0;
		const cat = d.type === '2', young = n(d.age) < 6, count = clamp(n(d.count) || 1, 1, 5);
		const msize = clamp(n(d.size) || 2, 1, 4), health = clamp(n(d.health) || 1, 1, 3);
		const look = d.max ? MAX : { cat, c1: n(d.c1), c2: n(d.c2), c3: n(d.c3), fur: n(d.fur) || 1, breed: d.breed || '', breed2: d.breed2 || '', age: n(d.age), health, stand: !young };
		const key = JSON.stringify([look, young, count, msize, d.name]);
		if (key === drawn) return;
		drawn = key;
		const mine = ++turn;
		// The new listing is already visible while its meshes are being built.
		if (view?.ready) {
			figure.classList.remove('has3d');
			figure.classList.add('rebuilding');
		}
		if (view) await new Promise((done) => setTimeout(done, 120));
		if (lost || mine !== turn) return;
		if (!view) {
			view = stage(figure, {
				label: '', say,
				camera: { yaw: 0.18, pitch: 0.14, distance: 9.9, half: 0.172, aspect: 1, target: [0, 1.36, 0], tint: WARM },
				scene: group,
				lines: (name) => PET_LINES[name](view.pet.name, view.pet.count === 1),
			});
			if (!view) return;
			for (const [name, text] of [['pet', 'Pet'], ['paw', 'Shake a paw'], ['boop', 'Boop']]) {
				const button = Object.assign(document.createElement('button'), { type: 'button', textContent: text });
				button.dataset.act = name;
				button.addEventListener('click', () => view.act(name));
				bar.append(button);
			}
			move.addEventListener('click', toggleMove);
			document.addEventListener('petmove', () => { view.action = null; view.canvas.dataset.mood = 'rest'; rest(); });
			figure.append(say, bar, move);
		}
		const [meshes, extra] = await Promise.all([petMeshes(look), petMeshes({ props: true })]);
		things = extra;
		if (lost || mine !== turn) return;
		const kind = cat ? (young ? 'kitten' : 'cat') : young ? 'puppy' : 'dog';
		view.canvas.setAttribute('aria-label', `A model of ${count > 1 ? `${count} ${kind}s` : `a ${kind}`} for ${d.name}, not a real listing photo`);
		bar.setAttribute('aria-label', `Play with ${d.name}`);
		aim(view, cat, young, count, msize, meshes);
		view.rest = cat ? CAT_REST : REST;
		if (view.meshes && view.meshes !== meshes) view.r.free(Object.values(view.meshes));
		Object.assign(view, { meshes, pet: { cat, young, count, size: msize, name: d.name, scarf: !!d.max }, pose: { ...view.rest }, action: null, ready: true });
		view.canvas.dataset.mood = 'rest';
		view.canvas.dataset.pet = [kind, count, look.max ? 'max' : [look.c1, look.c2, look.c3].join('-'), look.fur || 3].join(' ');
		figure.classList.remove('rebuilding');
		figure.classList.add('has3d');
		rest();
		view.wake();
	};
	new MutationObserver(sync).observe(photo, { attributeFilter: ['src'] });
	new MutationObserver(sync).observe(figure, { attributeFilter: ['data-type', 'data-c1', 'data-c2', 'data-c3', 'data-fur', 'data-age', 'data-count', 'data-name', 'data-max', 'data-size', 'data-health', 'data-breed', 'data-breed2'] });
	const donorView = $('view-donor');
	if (donorView) new MutationObserver(() => {
		if (!donorView.classList.contains('hidden') && view?.ready) {
			view.goal = view.yaw = view.camera.yaw;
			view.pitchGoal = view.pitch = view.camera.pitch;
			view.zoomGoal = view.zoom = 1;
			view.wake();
		}
	}).observe(donorView, { attributeFilter: ['class'] });
	const receipt = $('pledge-receipt');
	if (receipt) new MutationObserver(() => { if (view?.ready && receipt.textContent) view.act('happy'); }).observe(receipt, { childList: true, characterData: true, subtree: true });
	await sync();
}

/** Shared live 3D portrait host for Rescuer live preview and Sponsor pet spotlight. */
async function extraStage(hostId, withControls = false) {
	const figure = $(hostId);
	if (!figure) return;
	const say = withControls ? Object.assign(document.createElement('p'), { className: 'playsay' }) : null;
	if (say) say.setAttribute('aria-live', 'polite');
	const bar = withControls ? Object.assign(document.createElement('div'), { className: 'playbar' }) : null;
	if (bar) bar.setAttribute('role', 'group');
	let view = null, turn = 0, drawn = '';
	const sync = async () => {
		if (lost) return;
		const d = figure.dataset;
		if (!d.type) {
			turn++;
			drawn = '';
			if (view) view.ready = false;
			figure.classList.remove('has3d');
			return;
		}
		const n = (v) => Number(v) || 0;
		const cat = d.type === '2', young = n(d.age) < 6, count = clamp(n(d.count) || 1, 1, 5);
		const msize = clamp(n(d.size) || 2, 1, 4), health = clamp(n(d.health) || 1, 1, 3);
		const look = d.max ? MAX : { cat, c1: n(d.c1), c2: n(d.c2), c3: n(d.c3), fur: n(d.fur) || 1, breed: d.breed || '', breed2: d.breed2 || '', age: n(d.age), health, stand: !young };
		const key = JSON.stringify([look, young, count, msize, d.name]);
		if (key === drawn) return;
		drawn = key;
		const mine = ++turn;
		if (view?.ready) figure.classList.add('rebuilding');
		if (view) await new Promise((done) => setTimeout(done, 120));
		if (lost || mine !== turn) return;
		if (!view) {
			view = stage(figure, {
				label: '', say,
				camera: { yaw: 0.18, pitch: 0.14, distance: 9.9, half: 0.175, aspect: 1, target: [0, 1.32, 0], tint: WARM },
				scene: group,
				lines: (name) => PET_LINES[name](view.pet.name, view.pet.count === 1),
			});
			if (!view) return;
			if (bar) {
				for (const [name, text] of [['pet', 'Pet'], ['paw', 'Shake a paw'], ['boop', 'Boop']]) {
					const button = Object.assign(document.createElement('button'), { type: 'button', textContent: text });
					button.dataset.act = name;
					button.addEventListener('click', () => view.act(name));
					bar.append(button);
				}
				figure.append(say, bar);
			}
		}
		const [meshes, extra] = await Promise.all([petMeshes(look), petMeshes({ props: true })]);
		things = extra;
		if (lost || mine !== turn) return;
		const kind = cat ? (young ? 'kitten' : 'cat') : young ? 'puppy' : 'dog';
		view.canvas.setAttribute('aria-label', `Live 3D preview of ${d.name || 'this pet'}`);
		if (bar) bar.setAttribute('aria-label', `Play with ${d.name || 'this pet'}`);
		aim(view, cat, young, count, msize, meshes);
		view.rest = cat ? CAT_REST : REST;
		if (view.meshes && view.meshes !== meshes) view.r.free(Object.values(view.meshes));
		Object.assign(view, { meshes, pet: { cat, young, count, size: msize, name: d.name || 'This pet', scarf: !!d.max }, pose: { ...view.rest }, action: null, ready: true });
		if (say) say.textContent = say.dataset.rest = `Meet ${d.name || 'this pet'} in 3D.`;
		view.canvas.dataset.mood = 'rest';
		figure.classList.remove('rebuilding');
		figure.classList.add('has3d');
		view.wake();
	};
	new MutationObserver(sync).observe(figure, { attributeFilter: ['data-type', 'data-c1', 'data-c2', 'data-c3', 'data-fur', 'data-age', 'data-count', 'data-name', 'data-max', 'data-size', 'data-health', 'data-breed', 'data-breed2'] });
	await sync();
}

try {
	const probe = document.createElement('canvas').getContext('webgl2');
	if (probe) {
		probe.getExtension('WEBGL_lose_context')?.loseContext();
		ask();
		Promise.all([home(), meet(), extraStage('rescuer-stage', false), extraStage('sponsor-stage', true)]).catch((error) => { console.warn('3D scenes are off:', error.message); giveUp(); });
		document.addEventListener('visibilitychange', () => { if (!document.hidden) views.forEach((v) => v.wake()); });
		document.addEventListener('petshot', () => views.forEach((v) => { if (v.ready && v.canvas.closest('.meet-photo')) paint(v, performance.now()); }));
		const busy = $('photo-busy');
		if (busy) new MutationObserver(() => { if (!photoBusy()) views.forEach((v) => v.wake()); }).observe(busy, { attributeFilter: ['class'] });
	}
} catch (error) {
	console.warn('3D scenes are off:', error.message); // the pictures and text underneath stay
}
