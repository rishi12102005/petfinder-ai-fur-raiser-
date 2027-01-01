import { ball, egg, limb, melt, carve, sculpt, cuff, wound, smooth, locks, place, mul, colour, mix, near, LOCK, FUR, GLOSS, PLAIN, shape, moved } from './sculpt.js?v=9';
import { breedSpec, blendBreedSpec } from './breeds.js?v=9';
import { standDims, standBody, sculptStanding, zones, outline, sizeScale, pawPad, buildClaws, buildCone } from './stand.js?v=9';

const COATS = { 1: '#282424', 2: '#7a4726', 3: '#d98426', 4: '#e8b346', 5: '#eedbb0', 6: '#858280', 7: '#f7f3ec' };
const ramp = (v, a, b) => Math.max(0, Math.min(1, (v - a) / (b - a)));
const pause = () => new Promise((done) => setTimeout(done));
const plain = (c, fur = 0) => () => ({ c: colour(c), fur });

function whiskers(c, z0 = 0.43) {
	const P = [], N = [], C = [], E = [], I = [];
	for (const s of [-1, 1]) for (const [rise, droop, sweep] of [[0.028, 0.04, 0.14], [0, 0.065, 0.17], [-0.028, 0.095, 0.19]]) {
		const first = P.length / 3;
		for (let k = 0; k <= 8; k++) {
			const t = k / 8, half = 0.0044 * Math.pow(1 - t, 1.35);
			const x = s * (0.095 + t * 0.36 - 0.03 * t * t);
			const y = -0.17 + rise * (1 + t * 0.5) - droop * t * t;
			const z = z0 - sweep * t * t;
			for (const side of [-1, 1]) { P.push(x, y + half * side, z); N.push(0, 0.3, 0.95); C.push(...c); E.push(0, 1); }
		}
		for (let k = 0; k < 8; k++) { const q = first + k * 2; I.push(q, q + 1, q + 2, q + 1, q + 3, q + 2); }
	}
	return { pos: new Float32Array(P), nrm: new Float32Array(N), col: new Float32Array(C), extra: new Float32Array(E), idx: new Uint32Array(I) };
}

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const HIP = 0.7;
// Everyday cats keep the plain shape, with the coat the form asks for.
const EVERYDAY = { 'Domestic Short Hair': {}, 'Domestic Medium Hair': { furMin: 2, ruff: 1.15 }, 'Domestic Long Hair': { furMin: 3, ruff: 1.35 }, 'Mixed Breed': {} };
const HEADS = { round: [1.04, 1, 1.08], wedge: [0.95, 1.04, 0.92], longwedge: [0.9, 1.1, 0.84], flat: [1.06, 0.82, 1.1], modwedge: [1, 1, 1] };
// Turns a breed's researched shape into the numbers the sculpture uses.
function catSpec(breed, breed2 = '') {
	if (!breed && !breed2) return {};
	const b = blendBreedSpec(breed || 'Domestic Short Hair', breed2, 2);
	if (EVERYDAY[b.name] && !breed2) return EVERYDAY[b.name];
	const [wide, long, jowl] = HEADS[b.head] || HEADS.modwedge;
	const coat = b.coat;
	const isFlat = b.head === 'flat';
	return {
		skullW: clamp(b.skull * wide, 0.82, 1.2),
		snout: isFlat ? clamp(0.28 + 0.45 * b.muzzle, 0.42, 0.56) : clamp((0.45 + 0.55 * b.muzzle) * long, 0.62, 1.3),
		cheekW: clamp(b.cheek * jowl, 0.82, 1.22),
		leg: clamp(b.leg, 0.6, 1.25), body: clamp(b.body, 0.86, 1.22), girth: clamp(b.girth, 0.8, 1.22), neck: clamp(b.neck, 0.8, 1.25),
		earS: clamp(b.earSize, 0.66, 1.4), ears: b.ear, folded: b.ear === 'fold', roundEar: b.ear === 'small' || b.ear === 'wide',
		earPos: b.ear === 'fold' ? [0.33, 0.34, 0.09] : b.ear === 'wide' || isFlat ? [0.34, 0.23, 0.01] : b.ear === 'large' ? [0.3, 0.28, -0.02] : null,
		noseY: isFlat ? -0.055 : 0, flatFace: isFlat, coat,
		furMin: coat === 'long' ? 2 : coat === 'medium' ? 2 : 1,
		furMax: coat === 'long' || coat === 'medium' ? 3 : coat === 'wire' || coat === 'curly' ? 1 : 2,
		ruff: b.ruff ? 1.22 : 0, cloud: coat === 'plush' || (isFlat && coat === 'long'), tail: b.tail, pat: b.pattern === 'mackerel' ? 'tabby' : b.pattern === 'classic' ? 'marbled' : b.pattern,
		polydactyl: !!b.polydactyl, eye: b.eye, nose: b.nose, fixed: b.fixed, dilute: b.name.startsWith('Dilute'),
	};
}

export async function buildCat({ c1, c2, c3, fur: length, breed = '', breed2 = '', age = 24, health = 1, stand }, thin = 1) {
	const spec = { ...catSpec(breed, breed2) };
	const raw = stand ? blendBreedSpec(breed || 'Domestic Short Hair', breed2, 2) : null;
	const face = breed ? blendBreedSpec(breed, breed2, 2).head : '';
	const grown = Boolean(raw), eyeK = grown ? 0.78 : Number(age) >= 6 ? 0.84 : 0.96;
	if (grown && face !== 'flat') spec.snout = (spec.snout || 1) * 1.08;
	const folded = !!spec.folded;
	const colorpoint = spec.pat === 'point' || spec.pat === 'mitted';
	const hairless = spec.coat === 'hairless';
	const tortie = spec.pat === 'tortie';
	const calico = spec.pat === 'calico';
	const rosette = spec.pat === 'rosette';
	const torbie = breed === 'Torbie';
	const snowshoe = breed === 'Snowshoe';
	const jpBob = breed === 'Japanese Bobtail';
	const senior = Number(age) >= 84;
	const userColor = Boolean(c1 && COATS[c1]);
	const useFixed = spec.fixed && (!userColor || (spec.fixed === '#121011' && c1 === 1) || (c1 === 6 && /Blue|Korat|Chartreux|Nebelung/.test(breed)));
	const fur = colour(useFixed ? spec.fixed : colorpoint ? '#efe2c9' : calico || spec.pat === 'van' ? '#f8f5ef' : hairless ? '#cfa397' : spec.pat === 'silver' ? '#d4d6d8' : (COATS[c1] || COATS[2]));
	const light = (c) => colour(COATS[c]).reduce((a, b) => a + b);
	const others = (useFixed ? [] : [c2, c3]).filter((c) => COATS[c]).sort((a, b) => light(b) - light(a));
	const paler = others.length && light(others[0]) > light(COATS[c1] ? c1 : 2) ? others.shift() : 0;
	const pale = paler ? colour(COATS[paler]) : mix(fur, colour('#fff6e8'), c1 === 1 ? 0.08 : 0.48);
	const third = others.length ? colour(COATS[others[0]]) : null;
	const pointCol = colour(c1 === 6 ? '#5f636b' : c1 === 3 || c1 === 4 ? '#b9641f' : '#3c291e'), ginger = colour(spec.dilute ? '#e3bd93' : '#dc731f'), charcoal = colour(spec.dilute ? '#828b98' : '#221e1d');
	const tabby = !useFixed && ['tabby', 'marbled', 'ticked', 'silver'].includes(spec.pat) || (!useFixed && !spec.pat && !third && [2, 3, 4, 6].includes(c1)) ? 1 : 0;
	const dark = spec.pat === 'marbled' ? colour('#201f20') : mix(fur, colour('#1e1008'), 0.62);
	const frost = colour('#f4efe8');
	const reqFur = Number(length) || 1;
	const effFur = reqFur === 1 && spec.coat === 'long' ? 1.45 : Math.min(spec.furMax ?? 3, Math.max(spec.furMin ?? 1, reqFur));
	const long = spec.coat === 'wire' || spec.coat === 'curly' ? 0.09 : effFur <= 1 ? 0.07 : effFur < 2 ? 0.11 : effFur === 2 ? 0.14 : 0.21;
	const kink = spec.coat === 'curly' || spec.coat === 'wire' ? 5 : 1;
	const grow = (base, density, style) => locks(base, density * thin, (p, n) => {
		const s = !hairless && style(p, n);
		return s && { ...s, len: s.len * (spec.cloud ? 0.08 : long) / 0.13, width: s.width * (effFur >= 3 ? 1.18 : 1) / Math.sqrt(thin), wave: s.wave * kink, lift: (s.lift ?? 0.16) * (effFur >= 3 ? 0.65 : 1) };
	}, pale);
	const patch = (p, base, stripes) => {
		let c = base;
		if (calico) {
			const gSpot = ramp(Math.sin(p[0] * 4.4 + p[1] * 2.1 + 1.2) * Math.cos(p[2] * 3.8 - 0.6) + 0.35 * p[0], 0.26, 0.48);
			const bSpot = ramp(Math.sin(-p[0] * 4.1 + p[1] * 2.5 - 0.8) * Math.cos(p[2] * 4.2 + 0.7) - 0.35 * p[0], 0.30, 0.52);
			c = mix(mix(c, ginger, gSpot), charcoal, bSpot);
		} else if (rosette) {
			const cell = Math.sin(p[0] * 11.5 + Math.sin(p[1] * 5.2)) * Math.sin(p[1] * 11.5 + Math.cos(p[2] * 6.0)) * Math.cos(p[2] * 11.0);
			const core = ramp(cell, 0.42, 0.68);
			const ring = ramp(cell, 0.18, 0.38) * (1 - core * 0.85);
			c = mix(mix(c, colour('#9a4714'), core * 0.88), colour('#281408'), ring * 0.96);
		} else if (tortie) {
			const blot = ramp(Math.sin(p[0] * 9 + p[2] * 3) * Math.sin(p[1] * 8 + 1) + Math.sin(p[2] * 11 + p[0] * 5) * 0.6, 0.0, 0.3);
			c = mix(c1 === 6 && !spec.dilute ? colour('#858280') : charcoal, c1 === 6 && !spec.dilute ? colour('#eedbb0') : ginger, blot);
			if (torbie) {
				const up = stripes && p[1] > stripes.legH * 0.9;
				const sw = up ? Math.sin(p[2] * 26 + Math.sin(p[1] * 11) * 1.3) : Math.sin(p[1] * (stripes ? 34 : 18) + p[2] * 6);
				c = mix(c, charcoal, ramp(sw, 0.42, 0.8) * 0.55);
			}
		} else if (spec.pat === 'spotted') {
			const dot = ramp(Math.sin(p[0] * 17 + p[2] * 3) * Math.sin(p[1] * 16 + 1) * Math.sin(p[2] * 15 + p[0] * 4), 0.14, 0.32);
			c = mix(c, dark, dot * 0.9);
		} else if (spec.pat === 'ticked') {
			// Banded hairs read as an even coat, a little darker along the back.
			c = mix(c, dark, 0.1 + 0.3 * ramp(-p[2], -0.1, 0.5) + 0.06 * Math.sin(p[0] * 31) * Math.sin(p[2] * 29));
		} else if (spec.pat === 'van') {
			// Turkish Van: pure chalk-white body & legs; colour belongs strictly on head cap & plumed tail.
			c = fur;
		} else if (spec.pat === 'tuxedo') {
			c = colour(c1 === 7 ? COATS[1] : COATS[c1] || COATS[1]);
		} else {
			if (third) c = mix(c, third, ramp(Math.sin(p[0] * 6.1 + 1.3) * Math.sin(p[1] * 5.3 + 0.4) + Math.sin(p[2] * 7.2), 0.25, 0.55));
			if (tabby) {
				// Standing stripes circle the legs and run down the ribs.
				const up = stripes && p[1] > stripes.legH * 0.9;
				const wave = spec.pat === 'marbled'
					? Math.sin(stripes ? Math.hypot(p[2] * 13, (p[1] - stripes.legH - stripes.depth * 0.55) * 17) + p[0] * 3 : Math.hypot((Math.abs(p[0]) - 0.24) * 13, (p[1] - 0.62) * 13) + p[2] * 6)
					: up ? Math.sin(p[2] * 26 + Math.sin(p[1] * 11) * 1.3) : Math.sin(p[1] * (stripes ? 34 : 18) + Math.sin(p[0] * 7) * (stripes ? 0.6 : 1.8) + p[2] * 6);
				c = mix(c, dark, ramp(wave, 0.38, 0.78) * 0.88);
			}
		}
		return c;
	};
	const skin = (c, p) => hairless ? mix(c, dark, ramp(Math.sin(p[1]*47+3*Math.sin(p[0]*11+p[2]*9)),.8,1)*.2) : c;
	const shell = 0.018 + long * 0.08;
	const m = {};

	const poly = !!spec.polydactyl;
	const lightPaws = ['tuxedo', 'mitted', 'van', 'calico'].includes(spec.pat) || paler === 7 || [3, 4, 5, 7].includes(c1);
	const darkBeans = (c1 === 1 && !lightPaws) || (colorpoint && spec.pat !== 'mitted') || spec.fixed === '#1d1b1b';
	const beanCol = colour(darkBeans ? '#352727' : lightPaws ? '#e0898d' : '#b26f72');
	const rise = ((spec.neck || 1) - 1) * 0.4;
	const body = melt(0.2, egg([0, 0.62, -0.18], [0.46, 0.56, 0.46]), egg([0, 0.96, 0.02], [0.33, 0.45, 0.3]), limb([0, 1.05, 0], [0, 1.46 + rise, 0.08], 0.25, 0.22));
	const hindToes = (s) => [-0.06, 0, 0.06].map((x) => limb([s * 0.43 + x, 0.18, 0.34], [s * 0.43 + x, 0.01, 0.44], 0.01));
	const haunch = [-1, 1].map((s) => carve(melt(0.075,
		egg([s * 0.36, 0.33, -0.12], [0.24, 0.34, 0.4]),
		limb([s * 0.4, 0.24, -0.06], [s * 0.43, 0.1, 0.08], 0.085, 0.072),
		egg([s * 0.43, 0.08, 0.2], [0.14, 0.085, 0.23])), 0.012, ...hindToes(s)));
	const fRx = poly ? 0.168 : 0.14;
	const front = (s) => {
		const parts = [limb([s * 0.16, 0.86, 0.18], [s * 0.17, 0.12, 0.43], 0.13, 0.092), egg([s * 0.175, 0.095, 0.5], [fRx, 0.095, 0.17])];
		if (poly) parts.push(egg([s * 0.175 - s * fRx * 0.88, 0.098, 0.56], [fRx * 0.42, 0.075, 0.095]));
		return melt(0.085, ...parts);
	};
	// 3 carved grooves = 4 feline toes (plus 4th medial thumb groove on polydactyl mitten paws).
	const toes = (s) => [
		...[-0.062, 0, 0.062].map((x) => limb([s * 0.175 + x, 0.2, 0.61], [s * 0.175 + x, 0.01, 0.7], 0.011)),
		...(poly ? [limb([s * 0.175 - s * 0.125, 0.19, 0.56], [s * 0.175 - s * 0.16, 0.01, 0.65], 0.011)] : []),
	];
	const seatedFrontPaws = [-1, 1].map((s) => ({ x: s * 0.175, y: 0.095, z: 0.5, rx: fRx, ry: 0.095, rz: 0.17, s, front: true, poly }));
	const seatedHindPaws = [-1, 1].map((s) => ({ x: s * 0.43, y: 0.08, z: 0.2, rx: 0.14, ry: 0.085, rz: 0.23, s, front: false, poly: false }));
	const seatedAllPaws = [...seatedFrontPaws, ...seatedHindPaws];
	const paint = (p) => {
		const chest = ramp(p[2], 0.02, 0.3) * ramp(0.28 - Math.abs(p[0]), 0, 0.14) * ramp(p[1], 0.3, 0.7);
		const sock = ramp((colorpoint || spec.pat === 'tuxedo' ? 0.38 : 0.22) - p[1], 0, 0.09) * ramp(p[2], 0.22, 0.45);
		const wrapped = under(p);
		const white = spec.pat === 'tuxedo' || spec.pat === 'mitted' ? colour('#f7f3ec') : pale;
		const base = colorpoint && spec.pat !== 'mitted' ? mix(fur, pointCol, sock * 0.94) : mix(patch(p, fur), white, Math.max(chest * (rosette ? 0.72 : 1), sock));
		const pad = pawPad(p, seatedAllPaws, true);
		return { c: mix(skin(base, p), beanCol, pad * 1.45), fur: pad > 0.22 || wrapped || hairless ? 0 : p[1] < 0.25 ? 0.012 : shell };
	};
	const coat = (p) => {
		if (hairless || under(p, 0.01)) return null;
		if (p[1] > 0.18 && p[2] > 0.2 && under(p, 0.13)) return { len: p[1] > mid ? 0.06 : 0.08, width: 0.022, wave: 0.008, comb: [0, -1, 0.2] };
		if (p[1] < 0.25 || (p[2] > 0.4 && p[1] < 0.5)) return null;
		const r = spec.ruff && p[1] > 0.8 ? spec.ruff : 1;
		if (spec.cloud) return { len: 0.11 * r, width: 0.038, wave: 0.008, comb: [p[0] * 0.9, -0.28, 0.4], lift: 0.46, tip: 0.1 };
		return { len: 0.13 * r, width: 0.028, wave: 0.008, comb: [p[0] * 0.3, -1, -0.15], tip: 0.12 };
	};
	const dims = grown ? standDims(raw, true) : null, frameJ = grown ? standBody(dims, { cat: true, polydactyl: poly }) : null;
	const standPaws = frameJ ? [...frameJ.bodyPaws, ...frameJ.frontPaw] : [];
	const serious = Number(health) === 3;
	const mid = grown ? dims.legH * (serious ? 0.42 : 0.4) : 0.34, half = grown ? dims.legH * (serious ? 0.16 : 0.12) : serious ? 0.13 : 0.1;
	const wrapAt = cuff(grown ? frameJ.wrap(serious) : limb([-0.165, 0.5, 0.29], [-0.175, 0.2, 0.42], 0.132, 0.122), mid, half);
	const under = (p, gap = 0.02) => Number(health) >= 2 && wrapAt(p[0], p[1], p[2]) < gap;
	const paintStanding = (p) => {
		const z = zones(p, dims);
		const socks = colorpoint || spec.pat === 'tuxedo' || spec.pat === 'mitted';
		const white = spec.pat === 'tuxedo' || spec.pat === 'mitted' ? colour('#f7f3ec') : pale;
		let col = colorpoint ? mix(fur, pointCol, z.low) : patch(p, fur, dims);
		// Mitted cats have white feet below dark legs.
		const feet = spec.pat === 'mitted' ? ramp(dims.legH * 0.3 - p[1], 0, 0.07) : socks && !colorpoint ? z.low : 0;
		col = mix(col, white, Math.max(z.chest * (rosette ? 0.72 : 1), spec.pat === 'tuxedo' ? z.belly : 0, feet));
		const wrapped = under(p);
		const pad = pawPad(p, standPaws, true);
		return { c: mix(skin(col, p), beanCol, pad * 1.45), fur: wrapped || pad > 0.22 || hairless ? 0 : p[1] < 0.16 ? 0.012 : shell * (spec.cloud ? 1.45 : 1) };
	};
	m.body = grown ? sculptStanding(frameJ.body, frameJ.bounds, paintStanding)
		: shape(sculpt(carve(melt(0.1, body, ...haunch, front(-1)), 0.014, ...toes(-1)), [-0.66, -0.07, -0.72], [0.66, 1.66 + Math.max(0, rise), 0.72], 0.028, paint), spec, HIP);
	if (Number(health) >= 2) {
		const dressing = grown ? sculpt(wrapAt, ...frameJ.wrapBounds, 0.009, (p) => {
			const band = Math.abs(p[1] - mid) < 0.022;
			const vert = Math.abs(p[1] - mid) < 0.06 && (Math.abs(p[2] - frameJ.wrapZ) < 0.018 && p[0] < -frameJ.legX - 0.02 || Math.abs(p[0] + frameJ.legX) < 0.018 && p[2] > frameJ.wrapZ + 0.02);
			return { c: colour(vert || band ? '#d94d3a' : '#f7f3e9'), fur: 0 };
		}) : shape(sculpt(wrapAt, [-0.36, 0.08, 0.12], [0.02, 0.72, 0.58], 0.009, (p) => {
			const band = Math.abs(p[1] - mid) < 0.018 && p[2] > 0.32;
			const vert = Math.abs(p[0] + 0.17) < 0.016 && Math.abs(p[1] - mid) < 0.05 && p[2] > 0.34;
			return { c: colour(vert || band ? '#d94d3a' : '#f7f3e9'), fur: 0 };
		}), spec, HIP);
		m.bandage = wound(dressing);
	}
	const coatStanding = (p) => {
		if (hairless || p[1] < 0.18 || (long <= 0.07 && kink === 1) || (spec.cloud && kink === 1)) return null;
		if (under(p, 0.01)) return null;
		if (under([p[0], p[1] - 0.12, p[2]], 0.02)) return { len: 0.045, width: 0.022, wave: 0.008, comb: [0, -1, 0], lift: 0.1 };
		const r = spec.ruff && p[2] > dims.long * 0.2 && p[1] > dims.legH + dims.depth * 0.6 ? spec.ruff : 1;
		const short = p[1] < dims.legH * 0.85 ? 0.55 : 1;
		if (spec.cloud) return { len: 0.09 * r * short, width: 0.034, wave: 0.006, comb: [p[0] * 0.6, -0.6, -0.6], lift: 0.22, tip: 0.1 };
		return { len: 0.13 * r * short, width: 0.028, wave: 0.008, comb: [p[0] * 0.3, -0.7, -0.7], tip: 0.12 };
	};
	m.bodyLocks = grow(m.body, 230, grown ? coatStanding : coat);
	await pause();
	m.paw = grown ? sculptStanding(frameJ.paw, frameJ.pawBounds, paintStanding, 0.02)
		: shape(sculpt(carve(front(1), 0.014, ...toes(1)), [-0.04, -0.06, 0.02], [0.44, 1.06, 0.74], 0.02, paint), spec, HIP);
	m.pawLocks = grow(m.paw, 190, grown ? coatStanding : (p) => (hairless || p[1] < 0.3 || p[1] > 0.85 ? null : { len: 0.09, width: 0.022, wave: 0.005, comb: [0, -1, 0.2], tip: 0.1 }));
	const mapSeat = grown ? null : (v) => moved(v, spec, HIP);
	const clawHex = darkBeans ? '#8e827a' : '#d6cab9';
	m.bodyNails = buildClaws(grown ? frameJ.bodyPaws : [seatedFrontPaws[0], ...seatedHindPaws], { isCat: true, hex: clawHex, map: mapSeat });
	m.pawNails = buildClaws(grown ? frameJ.frontPaw : [seatedFrontPaws[1]], { isCat: true, hex: clawHex, map: mapSeat });
	await pause();

	m.hasTail = spec.tail !== 'none';
	if (m.hasTail) {
		const long5 = [[0, 0.16, -0.5], [-0.46, 0.13, -0.42], [-0.68, 0.11, 0.05], [-0.52, 0.11, 0.46], [-0.18, 0.12, 0.66]];
		const path = spec.tail === 'bob' || spec.tail === 'short'
			? [[0, 0.2, -0.5], [-0.12, 0.24, -0.58], [-0.22, 0.3, -0.6], [-0.3, 0.36, -0.58]].slice(0, spec.tail === 'short' ? 4 : 3)
			: spec.tail === 'kinked' ? [long5[0], long5[1], long5[2], [-0.8, 0.14, 0.32], [-0.62, 0.24, 0.44]] : long5;
		// A standing cat carries its tail up, from the rump. Persians/Himalayans carry a shorter plush brush.
		if (grown) {
			const up = spec.tail === 'bob' ? [[0, 0, 0], [0, 0.1, -0.08], [0, 0.18, -0.1]]
				: spec.tail === 'short' ? [[0, 0, 0], [0, 0.14, -0.12], [0, 0.28, -0.16]]
					: face === 'flat' && spec.tail === 'plume' ? [[0, 0, 0], [0, 0.14, -0.26], [0, 0.36, -0.38], [0, 0.58, -0.34], [0, 0.72, -0.22]]
						: spec.tail === 'kinked' ? [[0, 0, 0], [0, 0.2, -0.26], [0, 0.5, -0.36], [0.14, 0.66, -0.28], [0.02, 0.72, -0.14]]
							: [[0, 0, 0], [0, 0.18, -0.27], [0, 0.48, -0.4], [0, 0.8, -0.36], [0, 1.02, -0.2]];
			path.splice(0, path.length, ...up);
		}
		// A proportionately short full tail is distinct from a bobtail.
		if (spec.tail === 'short') {
			const full = grown ? [[0,0,0],[0,0.14,-0.21],[0,0.34,-0.31],[0.05,0.58,-0.26],[0.09,0.69,-0.16]]
				: long5.map(([x,y,z]) => [x*0.86,y,-0.5+(z+0.5)*0.78]);
			path.splice(0,path.length,...full);
		}
		const thick = { whip: 0.062, plume: 0.115, bob: 0.118 }[spec.tail] || 0.088;
		const curve = spec.tail === 'kinked' ? path : smooth(path);
		const radius = i => thick * (1 - (spec.tail === 'whip' ? 0.58 : spec.tail === 'plume' ? 0.32 : 0.48) * i / (curve.length-1));
		const tailSegs = curve.slice(1).map((p, i) => limb(curve[i], p, radius(i), radius(i+1)));
		if (jpBob) tailSegs.push(ball(path.at(-1), 0.145)); // chrysanthemum pom-pom tail
		const tail = melt(0.06, ...tailSegs);
		m.tail = sculpt(tail, grown ? [-0.35, -0.25, -0.65] : [-1, -0.06, -0.8], grown ? [0.4, 1.3, 0.25] : [0.2, 0.52, 0.84], 0.024, (p) => {
			const tRing = tabby && spec.pat !== 'ticked' ? ramp(Math.sin((grown ? p[1] + p[2] : p[2] - p[0]) * 18), 0.45, 0.85) * 0.82 : 0;
			return {
				c: colorpoint ? mix(fur, pointCol, grown ? 0.92 : ramp(p[2], -0.2, 0.55) * 0.92)
					: spec.pat === 'van' ? colour(COATS[c1 === 7 ? 3 : c1] || COATS[3]) : mix(mix(patch(p, fur), dark, tRing), pale, ramp(p[0], -0.4, -0.18) * ramp(p[2], 0.45, 0.62)),
				fur: hairless ? 0 : shell,
			};
		});
		m.tailLocks = grow(m.tail, 230, (p) => (hairless || (grown && kink === 1 && (long <= 0.07 || spec.cloud)) ? null : { len: (spec.tail === 'plume' || spec.tail === 'bob' ? 0.2 : 0.12) * (grown ? 0.62 : 1), width: 0.028, wave: 0.008, comb: p[2] > 0 ? [1, 0, 0.5] : [-1, 0, 0.4], tip: 0.12 }));
	}
	await pause();

	const sw = spec.skullW || 1, sn = spec.snout || 1, isFlat = face === 'flat';
	// A grown cat's wide skull and wide cheeks must not add up to a flat disc.
	const cw = breed ? Math.min(spec.cheekW || 1, 1.08 / sw) : spec.cheekW || 1;
	// Round and flat faces are tall as well as wide.
	const tallK = isFlat ? 1.14 : face === 'round' ? 1.08 : 1;
	const wedgeEye = face === 'longwedge' || face === 'wedge';
	m.eyeX = clamp(0.19 * Math.sqrt(sw), 0.173, 0.208);
	m.eyeTilt = wedgeEye ? 0.14 : 0;
	m.eyeHeight = wedgeEye ? 0.84 : face === 'round' || isFlat ? 1.04 : 1;
	const muzZ = isFlat ? 0.18 * sn : 0.35 * sn;
	const skullRaw = melt(0.125,
		egg([0, 0.02, isFlat ? 0.01 : -0.02], [0.49 * sw, 0.42 * tallK, isFlat ? 0.39 : 0.41]),
		...[-1, 1].map((s) => egg([s * 0.22 * sw * cw, -0.12, isFlat ? 0.11 : 0.09], [(breed ? 0.26 : 0.28) * cw, 0.23, isFlat ? 0.25 : 0.27])),
		// Sculpted orbital brow ridges and lower cheek rims so cat eyes sit inside real sockets.
		...[-1, 1].map((s) => egg([s * m.eyeX, 0.145, isFlat ? 0.28 : 0.305], [0.13 * eyeK, 0.064, 0.10])),
		...[-1, 1].map((s) => egg([s * (m.eyeX + 0.025), -0.06, isFlat ? 0.28 : 0.30], [0.14 * eyeK, 0.072, 0.105])),
		ball([-0.08, isFlat ? -0.125 : -0.175, muzZ], isFlat ? 0.092 : 0.115),
		ball([0.08, isFlat ? -0.125 : -0.175, muzZ], isFlat ? 0.092 : 0.115),
		egg([0, isFlat ? -0.21 : -0.27, isFlat ? 0.16 * sn : 0.27 * sn], [0.125, 0.082, isFlat ? 0.095 : 0.14]));
	// Subtle fine brow wrinkles on hairless Sphynx cats.
	const skull = hairless ? (x, y, z) => skullRaw(x, y, z) + (y > 0.12 && z > 0.05 && Math.abs(x) < 0.22 ? Math.sin(y * 58) * 0.0026 : 0) : skullRaw;
	const head = carve(skull, 0.034, ...[-m.eyeX, m.eyeX].map((x) => egg([x, 0.04, isFlat ? 0.335 : 0.365], [0.134 * eyeK, 0.12 * eyeK * m.eyeHeight, 0.15])));
	const broad = Math.max(1, sw, cw);
	m.head = sculpt(head, [-0.66 * broad, -0.5, -0.52], [0.66 * broad, 0.52, 0.66], 0.019, (p) => {
		const muzzle = near(p, [0, -0.21, 0.42 * sn], 0.19, 0.1);
		const blaze = third || !paler ? 0 : ramp(0.07 - Math.abs(p[0]), 0, 0.05) * ramp(p[2], 0.2, 0.35);
		const brow = (tabby || rosette) * ramp(p[1], 0.11, 0.24) * ramp(p[2], 0.08, 0.28) * ramp(Math.sin(p[0] * 36), 0.46, 0.9);
		const mascara = (tabby || rosette) * ramp(Math.abs(p[0]), 0.18, 0.3) * ramp(0.06 - Math.abs(p[1] + 0.04), 0, 0.03) * ramp(p[2], 0.12, 0.28);
		const faceMask = ramp(p[2], 0.15, 0.4);
		const mask = colorpoint ? near(p, [0, -0.09, 0.4], 0.24, 0.22) : 0;
		const headBase = spec.pat === 'van' ? (p[1] > 0.1 && Math.abs(p[0]) > 0.07 ? colour(COATS[c1 === 7 ? 3 : c1] || COATS[3]) : fur)
			: rosette && p[1] > 0.06 && p[2] > 0.05 ? fur : patch(p, fur);
		let col = colorpoint ? mix(fur, pointCol, mask * 0.94) : mix(mix(headBase, rosette ? colour('#281408') : dark, Math.max(brow, mascara) * 0.86), pale, Math.max(muzzle * (c1 === 1 && !paler ? 0.12 : 1), blaze));
		if (snowshoe) {
			// Snowshoe signature white inverted-V blaze across the muzzle and nose bridge.
			const vHalf = Math.max(0.02, 0.16 * ramp(0.04 - p[1], 0, 0.24));
			const invV = ramp(vHalf - Math.abs(p[0]), 0, 0.035) * ramp(p[2], 0.24, 0.36) * ramp(0.04 - p[1], 0, 0.08);
			col = mix(col, colour('#f7f3ec'), invV);
		} else if (spec.pat === 'mitted') {
			col = mix(col, colour('#f7f3ec'), near(p, [0, -0.29, 0.34 * sn], 0.1, 0.05)); // crisp white chin
		}
		if (senior) {
			const browFrost = Math.max(near(p, [-m.eyeX, 0.16, 0.34], 0.08, 0.06), near(p, [m.eyeX, 0.16, 0.34], 0.08, 0.06));
			col = mix(col, frost, Math.max(muzzle * 0.78, browFrost * 0.6));
		}
		if (spec.pat === 'tuxedo') col = mix(col, colour('#f7f3ec'), Math.max(muzzle, ramp(0.06 - Math.abs(p[0]), 0, 0.04) * ramp(p[2], 0.2, 0.35) * ramp(0.1 - p[1], 0, 0.1)));
		// Soft orbital socket darkening so the eye transitions smoothly into the eyelid contour.
		const orbit = Math.max(near(p, [-m.eyeX, 0.04, 0.34], 0.115 * eyeK, 0.04), near(p, [m.eyeX, 0.04, 0.34], 0.115 * eyeK, 0.04));
		col = mix(col, colour('#1a100c'), orbit * 0.34);
		return { c: col, fur: hairless ? 0 : shell * (1 - faceMask) + 0.01 };
	});
	m.headLocks = grow(m.head, 260, (p) => {
		if (p[2] > 0.2 || p[1] > 0.3 || (p[2] > 0.06 && Math.abs(p[0]) < 0.34 && p[1] > -0.28)) return null;
		return { len: 0.09 + ramp(-p[1], 0, 0.3) * 0.05, width: 0.02, wave: 0.004, comb: [p[0] * 1.6, -0.5, -0.7], tip: 0.15 };
	});
	await pause();

	const es = spec.earS || 1;
	for (const s of [-1, 1]) {
		const tipR = spec.roundEar ? 0.068 : 0.026;
		const curled = spec.ears === 'curl';
		const cone = curled
			? melt(0.05, limb([0, -0.04, 0], [s * 0.1 * es, 0.26 * es, 0], 0.19 * es, 0.09 * es), limb([s * 0.1 * es, 0.26 * es, 0], [s * 0.06 * es, 0.38 * es, -0.16], 0.09 * es, 0.03))
			: folded
			? melt(0.03, limb([0, 0.02, -0.02], [s * 0.13, 0.05, 0.07], 0.16, 0.11), limb([s * 0.13, 0.05, 0.07], [s * 0.2, -0.09, 0.19], 0.11, 0.045))
			: melt(0.05, limb([0, -0.04, 0], [s * 0.105 * es, 0.35 * es, -0.02], 0.21 * es, tipR), egg([0, -0.04, 0], [0.19 * es, 0.11, 0.12]));
		const inner = limb([s * 0.005, 0.03, 0], [s * 0.082 * es, 0.26 * es, 0], 0.12 * es, 0.008);
		const shape = folded ? (x, y, z) => cone(x, y, z * 1.25) / 1.1 : (x, y, z) => cone(x, y, z * 1.85) / 1.4;
		const earCol = colorpoint ? pointCol : calico ? (s < 0 ? ginger : charcoal) : (third || fur);
		m[s < 0 ? 'earL' : 'earR'] = sculpt(folded ? shape : carve(shape, 0.022, (x, y, z) => inner(x, y, (z - 0.13) * 1.3)), [-0.4, -0.22, -0.24], [0.4, Math.max(0.48, 0.52 * es), 0.24], 0.014,
			(p) => ({ c: !folded && p[2] > 0.005 && inner(p[0], p[1], 0) < 0 ? colour('#ebb0a6') : earCol, fur: hairless ? 0 : 0.012 }));
		m[s < 0 ? 'earTuftL' : 'earTuftR'] = spec.ears === 'tufted' ? locks(m[s < 0 ? 'earL' : 'earR'], 420 * thin, (p) => (p[1] > 0.3 * es ? { len: 0.13, width: 0.014, wave: 0.003, comb: [s * 0.4, 1, 0], lift: 0.02 } : null), pale) : null;
	}
	const irisOuter = spec.eye ? mix(colour(spec.eye), colour('#140c04'), 0.4) : colour(colorpoint ? '#144c8a' : calico || folded ? '#a65c00' : rosette ? '#2e6b12' : c1 === 1 ? '#995300' : c1 === 7 ? '#1d568c' : '#356b10');
	const irisInner = spec.eye ? mix(colour(spec.eye), colour('#fff6c0'), 0.3) : colour(colorpoint ? '#6ec4ff' : calico || folded ? '#ffd247' : rosette ? '#c2ed3e' : c1 === 1 ? '#ffc933' : c1 === 7 ? '#6ec4ff' : '#9ee637');
	m.eye = sculpt(ball([0, 0, 0], 0.095), [-0.12, -0.12, -0.12], [0.12, 0.12, 0.12], 0.009, (p) => {
		const slit = p[2] > 0.055 && Math.abs(p[0]) < 0.029 * (1 - (p[1] / 0.078) ** 2);
		const limbus = ramp(p[2], 0.044, 0.062);
		const glow = ramp(p[2], 0.054, 0.09) * (0.65 + 0.35 * ramp(-p[1], -0.06, 0.06));
		return { c: slit ? colour('#080402') : p[2] > 0.044 ? mix(colour('#180d07'), mix(irisOuter, irisInner, glow), limbus) : colour('#160c07') };
	});
	m.glint = sculpt(ball([0, 0, 0], 0.019), [-0.03, -0.03, -0.03], [0.03, 0.03, 0.03], 0.006, plain('#ffffff'));
	m.glintSm = sculpt(ball([0, 0, 0], 0.0085), [-0.02, -0.02, -0.02], [0.02, 0.02, 0.02], 0.005, plain('#fff5e6'));
	m.lid = sculpt(carve(ball([0, 0, 0], 0.112), 0.008, ball([0, 0, 0], 0.099), egg([0, -0.2, 0], [0.32, 0.2, 0.32])),
		[-0.13, -0.03, -0.13], [0.13, 0.13, 0.13], 0.008, (p) => ({ c: p[1] < 0.015 ? colour('#1d110a') : mix(fur, colour('#1c0f08'), 0.25) }));
	m.lowerLid = sculpt(carve(ball([0, 0, 0], 0.11), 0.008, ball([0, 0, 0], 0.098), egg([0, 0.175, 0], [0.32, 0.22, 0.32])),
		[-0.13, -0.13, -0.13], [0.13, 0.01, 0.13], 0.008, (p) => ({ c: p[1] > -0.045 ? colour('#23140d') : mix(fur, colour('#1c0f08'), 0.2) }));
	const arc = [-1, -0.5, 0, 0.5, 1].map((u) => [u * 0.085, 0.012 - u * u * 0.04, 0.088 - u * u * 0.03]);
	m.shut = sculpt(melt(0.008, ...[0, 1, 2, 3].map((i) => limb(arc[i], arc[i + 1], 0.011))), [-0.11, -0.06, 0.03], [0.11, 0.04, 0.12], 0.006, plain('#201008'));
	m.cover = sculpt(egg([0, 0, 0], [0.122, 0.108, 0.088]), [-0.14, -0.13, -0.11], [0.14, 0.13, 0.11], 0.012, () => ({ c: fur, fur: 0.01 }));
	const noseHex = spec.nose || (c1 === 1 && !paler ? '#3a2d2b' : '#d9776f');
	m.nose = sculpt(melt(0.025, limb([-0.028, 0.012, 0], [0.028, 0.012, 0], 0.022), ball([0, -0.012, 0.004], 0.02)), [-0.07, -0.05, -0.04], [0.07, 0.05, 0.04], 0.006, plain(noseHex));
	const out = (x, y) => { let z = 0.62 * Math.max(1, sn); while (z > 0.2 && head(x, y, z) > 0.008) z -= 0.003; return [x, y, z + Math.max(0, 1 - sn) * 0.07]; };
	const line = (pts) => pts.map(([x, y]) => out(x, y)).reduce((all, p, i, q) => (i ? [...all, limb(q[i - 1], p, 0.0075)] : all), []);
	m.smile = sculpt(melt(0.006, ...line([[0, -0.155], [0, -0.205]]), ...[-1, 1].flatMap((s) => line([[0, -0.205], [s * 0.04, -0.23], [s * 0.085, -0.225], [s * 0.115, -0.2]]))),
		[-0.15, -0.26, 0.3], [0.15, -0.13, 0.54 * Math.max(1, sn) + 0.04], 0.005, plain(c1 === 1 && !paler ? '#1a0d08' : '#4a2016'));
	m.tongue = sculpt(egg([0, -0.245, 0.4], [0.05, 0.034, 0.045]), [-0.07, -0.3, 0.33], [0.07, -0.19, 0.47], 0.007, plain('#e5767c'));
	m.whiskers = hairless ? null : whiskers(colour(c1 === 7 ? '#b9ada0' : '#f4ece0'), isFlat ? 0.35 : 0.43);
	m.snout = sn;
	m.flatFace = isFlat;
	m.noseY = isFlat ? -0.028 : (spec.noseY || -0.128);
	m.noseZ = isFlat ? 0.352 : 0.462 * sn;
	m.earPos = spec.earPos || [0.28, 0.3, -0.02];
	m.earFlare = face === 'longwedge' ? 0.34 : 0.22;
	m.bScale = [1, 1, 1];
	m.head0 = moved([0, HEAD[1] + rise * 0.7, HEAD[2]], spec, HIP);
	m.shoulder = moved([0.16, 0.86, 0.18], spec, HIP);
	m.tall = m.head0[1] / HEAD[1];
	m.eyeK = eyeK;
	if (grown) {
		m.standing = true;
		const ageK = Number(age) >= 12 ? 0.61 : 0.70;
		m.headK = ageK * clamp(raw.skull, 0.9, 1.06);
		m.head0 = [0, frameJ.neckEnd[1] + 0.13 * m.headK, frameJ.neckEnd[2] + 0.12 * m.headK];
		m.shoulder = frameJ.shoulder;
		m.rump = frameJ.rump;
		m.earTop = 0.3 + 0.4 * es;
		m.frame = outline(m);
	}
	await pause();
	if (Number(health) === 3) m.cone = buildCone(m.head, m.headLocks, grown, 0.29, 0.66,
		[-1, 1].flatMap((s) => [m[s < 0 ? 'earL' : 'earR'], m[s < 0 ? 'earTuftL' : 'earTuftR']].filter(Boolean).map((e) => [e, earAt(m, s, 0)])));
	if (m.cone && m.frame) m.frame = outline(m); // keep the cone in the picture
	return m;
}

const HEAD = [0, 1.76, 0.12];
const CAT_SIZE = { 1: [0.92, 0.92, 0.92], 2: [1, 1, 1], 3: [1.08, 1.07, 1.08], 4: [1.14, 1.12, 1.12] };
const earAt = (m, s, e) => {
	const ep = m.earPos || [0.28, 0.3, -0.02];
	return place([s * ep[0], ep[1], ep[2]], [e * -0.15, s * -0.18, s * (-(m.earFlare || 0.22) - e * 0.12)]);
};

export function catParts(m, pose, young, size = 2) {
	const list = [];
	const add = (mesh, matrix, mode = FUR) => list.push({ mesh, m: matrix, mode });
	const baseScale = m.standing ? sizeScale(size) : (young ? [0.9, 0.8, 0.9] : (CAT_SIZE[size] || CAT_SIZE[2])).map((v, i) => v * (m.bScale?.[i] ?? 1));
	const root = place([0, pose.hop || 0, pose.lean * 0.07], [pose.lean * 0.05, 0, 0], baseScale);
	const chest = mul(root, place([0, 0, 0], [0, 0, 0], [1 + pose.breath, 1 + pose.breath * 0.6, 1 + pose.breath]));
	add(m.body, chest);
	add(m.bodyLocks, chest, LOCK);
	if (m.bodyNails) add(m.bodyNails, chest, GLOSS);
	if (m.bandage) add(m.bandage, chest, 6); // gauze
	const shoulder = m.shoulder || [0.16, 0.86, 0.18];
	const wave = pose.wave || 0;
	const paw = mul(root, mul(place(shoulder, [-pose.paw * (m.standing ? 1.05 : 1.15), pose.paw * 0.12 + wave * 0.15, pose.paw * 0.1 + wave * 0.12]), place(shoulder.map((v) => -v))));
	add(m.paw, paw);
	add(m.pawLocks, paw, LOCK);
	if (m.pawNails) add(m.pawNails, paw, GLOSS);
	const tail = mul(root, m.standing ? place(m.rump, [0, 0, pose.wag * 0.2]) : mul(place([0, 0.16, -0.5], [0, pose.wag * 0.22, 0]), place([0, -0.16, 0.5])));
	if (m.hasTail !== false) {
		add(m.tail, tail);
		add(m.tailLocks, tail, LOCK);
		if (m.standing) for (const part of list.slice(-2)) part.curl = [(pose.lag || 0) * 0.25, 0, 0];
	}
	const head = mul(root, mul(place(m.head0 || HEAD, [0, 0, pose.headZ]), place([0, 0, 0], [pose.headX, pose.headY + (m.standing ? 0.38 : 0), 0], m.standing ? [m.headK, m.headK, m.headK] : young ? [1.2, 1.36, 1.14] : [1, 1, 1])));
	add(m.head, head);
	add(m.headLocks, head, LOCK);
	if (m.cone) add(m.cone, head, PLAIN);
	add(m.smile, head, PLAIN);
	if (m.whiskers) add(m.whiskers, head, PLAIN);
	const sn = m.snout || 1;
	if (pose.jaw > 0.2) add(m.tongue, mul(head, place([0, 0, Math.min(0.03, pose.jaw * 0.03) + (sn - 1) * 0.3])), GLOSS);
	add(m.nose, mul(head, place([0, m.noseY || -0.128, m.noseZ || 0.462 * sn], [0.15, 0, 0])), GLOSS);
	for (const s of [-1, 1]) {
		const k = m.eyeK || 1;
		const eyeZ = 0.258 + (1 - k) * 0.068 - (m.flatFace ? 0.028 : 0);
		const socket = mul(head, place([s * m.eyeX, 0.04, eyeZ], [0, s * 0.22, s * m.eyeTilt], young ? [1.02, 1.02 * m.eyeHeight, 0.98] : [k, k * m.eyeHeight, k]));
		if (pose.lid > 0.6) {
			add(m.cover, socket);
			add(m.shut, socket, PLAIN);
		} else {
			add(m.eye, socket, GLOSS);
			add(m.glint, mul(socket, place([-0.032, 0.034, 0.094])), PLAIN);
			add(m.glintSm, mul(socket, place([0.026, -0.024, 0.092])), PLAIN);
			add(m.lid, mul(socket, place([0, 0, 0], [-0.94 + pose.lid * 1.85, 0, 0])), PLAIN);
			if (m.lowerLid) add(m.lowerLid, socket, PLAIN);
		}
		const ear = mul(head, earAt(m, s, m.cone ? 0 : pose.ear));
		add(s < 0 ? m.earL : m.earR, ear);
		const tuft = s < 0 ? m.earTuftL : m.earTuftR;
		if (tuft) add(tuft, ear, LOCK);
	}
	const at = (matrix, p) => [0, 1, 2].map((r) => matrix[r] * p[0] + matrix[4 + r] * p[1] + matrix[8 + r] * p[2] + matrix[12 + r]);
	const touch = {
		nose: [at(head, [0, -0.13, 0.49]), 0.15], head: [at(head, [0, 0.22, 0.25]), 0.48],
		paw: [at(paw, m.standing ? [m.shoulder[0], 0.14, m.shoulder[2] + 0.1] : [0.17, 0.12, 0.55]), 0.22],
		other: [at(root, m.standing ? [-m.shoulder[0], 0.14, m.shoulder[2] + 0.1] : [-0.17, 0.12, 0.55]), 0.22],
	};
	return { list, touch, mouth: at(head, [0, -0.24, 0.5]) };
}
