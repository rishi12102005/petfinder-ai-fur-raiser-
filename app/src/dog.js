import { ball, egg, limb, melt, carve, sculpt, cuff, wound, smooth, locks, place, mul, colour, mix, near, LOCK, FUR, GLOSS, KNIT, FLOOR, PLAIN, shape, moved } from './sculpt.js?v=9';
import { breedSpec, blendBreedSpec } from './breeds.js?v=9';
import { standDims, standBody, sculptStanding, zones, outline, sizeScale, pawPad, buildClaws, buildCone } from './stand.js?v=9';
import { dogHead, dogBack, dogShade, dogSpots } from './heads.js?v=9';

const COATS = {
	max: ['#d4741f', '#f6d9a4', '#9e4410'], 1: ['#1e1b1b', '#2e2928', '#141212'], 2: ['#8c5229', '#ddb588', '#683819'],
	3: ['#d48a28', '#f6d89e', '#ab6016'], 4: ['#e3b247', '#fae4a8', '#c28b29'], 5: ['#e8ce9c', '#faf0d2', '#cfab6c'],
	6: ['#86817c', '#d5d0c8', '#645f5a'], 7: ['#ebe5db', '#ffffff', '#cfc6b6'],
};
const plain = (c, fur = 0) => () => ({ c: colour(c), fur });
const ramp = (v, a, b) => Math.max(0, Math.min(1, (v - a) / (b - a)));
const pause = () => new Promise((done) => setTimeout(done));

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const COAT_LENGTH = { smooth: 0.15, short: 0.26, double: 0.55, long: 0.95, silky: 1, curly: 1.1, wire: 0.4, corded: 1.2, hairless: 0 };
// Where the breed's name is its colour, the name wins over the form's colour.
const NAMED_COAT = { Black: 1, Chocolate: 2, Yellow: 4, White: 7 };
const EARS = { drop: 'flop', long: 'flop', button: 'semi', rose: 'semi', semi: 'semi', prick: 'point', bat: 'point', butterfly: 'point' };
// Turns a breed's researched proportions into the numbers the sculpture uses. Max keeps his own shape.
function dogSpec(breed, max, breed2 = '') {
	if (max) return {};
	const b = blendBreedSpec(breed, breed2, 1), ears = EARS[b.ear] || 'semi';
	const isBrachy = b.muzzle <= 0.45;
	return {
		ears, earRaw: b.ear, earLen: clamp(b.earSize * (b.ear === 'long' ? 1.3 : ears === 'point' ? 1 : 0.9), 0.55, 1.45),
		earW: clamp(b.ear === 'bat' || b.ear === 'butterfly' ? b.earSize * 1.15 : b.earSize, 0.7, 1.35),
		snout: isBrachy ? clamp(0.28 + 0.52 * b.muzzle, 0.42, 0.58) : clamp(0.5 + 0.55 * b.muzzle, 0.6, 1.35),
		cheekW: clamp(b.muzzleW, 0.74, isBrachy ? 1.12 : 1.24), skullW: clamp(b.skull, 0.84, 1.18),
		headK: clamp(b.head, 0.86, 1.16), leg: clamp(b.leg, 0.56, 1.3), body: clamp(b.body, 0.86, 1.26), girth: clamp(b.girth, 0.8, 1.22),
		chest: clamp(b.chest, 0.84, 1.24), tuck: clamp(b.tuck, 0, 1), neck: clamp(b.neck, 0.75, 1.35),
		coat: b.coat, fur: COAT_LENGTH[b.coat] ?? 0.55, curl: b.coat === 'curly' || b.coat === 'corded', silky: b.coat === 'silky',
		tail: b.tail, pat: b.pattern, noBlaze: b.pattern !== 'chest', wrinkle: b.wrinkle, beard: b.beard, topknot: b.topknot, crown: b.topknot && b.coat === 'curly',
		ruff: b.ruff ? 1.22 : 0, feather: b.feather, eye: b.eye, nose: b.nose, isBrachy,
		fixed: b.fixed, coatColour: /Labrador|White German/.test(b.name) ? NAMED_COAT[b.name.split(' ')[0]] : 0,
	};
}
const HIP = 1;

export async function buildDog({ c1, c2, c3, fur: hair, max, breed = '', breed2 = '', age = 24, health = 1, stand }, thin = 1) {
	const spec = dogSpec(breed, max, breed2);
	const raw = stand && !max ? blendBreedSpec(breed || 'Mixed Breed', breed2, 1) : null;
	const grown = Boolean(raw), eyeK = grown ? 0.76 : max || Number(age) >= 6 ? 0.84 : 0.98;
	// A grown face has a longer muzzle and narrower skull than a puppy's (except flat-faced breeds).
	if (grown) Object.assign(spec, {
		snout: spec.isBrachy ? clamp(0.28 + 0.52 * raw.muzzle, 0.42, 0.58) : clamp(0.4 + 0.68 * raw.muzzle, 0.6, 1.32),
		skullW: (spec.skullW || 1) * 0.94,
	});
	c1 = spec.coatColour || c1;
	if (spec.fixed) c2 = c3 = 0;
	const name = max ? '' : breed, form = dogHead(name), back = dogBack(name), spots = dogSpots(name);
	// The breed's own shade of the colour that was chosen.
	const shade = spec.fixed ? '' : dogShade(name, c1);
	const toned = (hex) => (shade ? `#${mix(colour(hex), colour(shade), 0.6).map((v) => Math.round(v * 255).toString(16).padStart(2, '0')).join('')}` : hex);
	const chosen = spec.fixed ? [spec.fixed, spec.fixed, spec.fixed] : COATS[c1] || COATS[2];
	const coatOf = chosen.map(toned);
	const light = (hex) => colour(hex).reduce((a, b) => a + b);
	const others = [c2, c3].filter((c) => COATS[c]).map((c) => COATS[c][0]).sort((a, b) => light(b) - light(a));
	const paler = others.length && light(others[0]) > light(chosen[0]) ? others.shift() : null;
	const darker = others.length && light(others[0]) < light(chosen[0]) - 0.15 ? others[0] : null;
	const hasSecondary = Boolean(paler || darker);
	// A golden or yellow second colour takes the breed's shade too; white stays white.
	const second = (hex) => {
		const code = [3, 4].find((c) => COATS[c].includes(hex)), tint = code && !spec.fixed ? dogShade(name, code) : '';
		return tint ? `#${mix(colour(hex), colour(tint), 0.6).map((v) => Math.round(v * 255).toString(16).padStart(2, '0')).join('')}` : hex;
	};
	const [furHex, paleHex, earHex] = max ? COATS.max : [
		spec.coat === 'hairless' ? '#b08f86' : coatOf[0],
		paler ? second(paler) : coatOf[1],
		spec.pat === 'mask' ? '#1c1716' : (others[0] ? second(others[0]) : coatOf[2]),
	];
	const earKind = max ? 'flop' : (spec.ears || 'flop');
	const pointy = earKind === 'point';
	const senior = !max && Number(age) >= 84;
	const baseHair = max ? 1 : [0.55, 0.26, 0.56, 0.92][hair] ?? 0.55;
	const furScale = Number(hair) === 1 && spec.fur > 0.5 ? 0.34 : (spec.fur ?? 1);
	const size = max ? 1 : spec.coat === 'hairless' ? 0.14 : Math.max(0.14, Math.min(1.05, baseHair * furScale));
	const grow = (base, density, style) => locks(base, density * thin / Math.sqrt(Math.max(0.24, size)), (p, n) => {
		const s = style(p, n);
		return s && {
			...s,
			len: s.len * size,
			wave: s.wave * size * (spec.curl ? 1.8 : spec.silky ? 0.65 : 1),
			width: s.width * (0.55 + 0.5 * size) / Math.sqrt(thin),
			lift: (s.lift ?? 0.14) * (size > 0.7 ? 0.65 : 1),
		};
	}, pale);
	const fur = colour(furHex), pale = colour(paleHex), ear = colour(earHex), patchCol = darker ? colour(second(darker)) : null;
	const darkMask = colour('#26201e'), tanPt = colour('#c66820'), frost = colour('#f2ede4');
	const dark = patchCol || mix(fur, darkMask, 0.75), white = colour('#f4f1ea');
	// Distinguish Bernese Mountain Dog (black body/head + rust points + white cross) and Fox Terriers (white body + patches) from hound tricolors (Beagle/Basset).
	const berneseTri = spec.pat === 'tricolor' && /Mountain Dog/.test(name);
	const terrierTri = spec.pat === 'tricolor' && /Fox Terrier/.test(name);
	const houndTri = spec.pat === 'tricolor' && !berneseTri && !terrierTri;
	const blueTongue = /Chow Chow|Shar Pei/.test(name);
	const shiba = /Shiba/.test(name);
	const patch = (p, base, part) => {
		let col = base;
		const body = !part, face = part === 1 && p[2] > 0.1;
		const blazeMark = face ? ramp(0.11 - Math.abs(p[0]), 0, 0.05) * ramp(p[2], 0.25, 0.4) : 0, muzzleMark = face ? near(p, [0, -0.22, 0.72 * sn], 0.3, 0.14) : 0;
		const wave = (a, b, c) => Math.sin(p[0] * a + 1.1) * Math.sin(p[1] * b + 0.5) + Math.sin(p[2] * c);
		if (spec.pat === 'spots') {
			const mark = c1 === 7 ? darkMask : fur, speck = Math.sin(p[0] * 31 + p[2] * 9) * Math.sin(p[1] * 29 + 1) * Math.sin(p[2] * 27 + p[0] * 11);
			const big = ramp(Math.sin(p[0] * 7.6 + 1.7) * Math.sin(p[1] * 6.9 + 0.4) + Math.sin(p[2] * 7.3 + 0.9), 0.5, 0.75);
			// A flecked or patched dog has a mostly solid head with a white blaze.
			const hood = part === 1 ? 1 - ramp(0.09 - Math.abs(p[0]), 0, 0.05) * ramp(p[2], 0.2, 0.4) : 0;
			col = mix(white, mark, spots === 'round' ? ramp(Math.sin(p[0] * 15 + p[2] * 4) * Math.sin(p[1] * 14 + 2) * Math.sin(p[2] * 13 + p[0] * 5), 0.16, 0.3)
				: spots === 'flecked' ? Math.max(hood, big, ramp(speck, 0.02, 0.2) * 0.6)
					: spots === 'speckled' ? Math.max(hood * 0.55, ramp(speck, 0.12, 0.3) * 0.7) : Math.max(hood, big));
		} else if (spec.pat === 'merle') {
			col = mix(mix(fur, colour('#9aa0a6'), 0.55), darkMask, ramp(wave(11, 9, 8), 0.5, 0.75));
		} else if (spec.pat === 'brindle') {
			// Fine, broken streaks that run down the ribs.
			const streak = ramp(Math.sin(p[2] * 34 + p[1] * 9 + Math.sin(p[1] * 13 + p[0] * 7) * 2.4), 0.45, 0.9);
			col = mix(col, darkMask, streak * (0.35 + 0.25 * Math.sin(p[1] * 21 + p[2] * 7)));
		} else if (spec.pat === 'blenheim') {
			col = mix(white, fur, ramp(wave(4.4, 3.6, 4), -0.05, 0.3));
		} else if (spec.pat === 'bicolor' || spec.pat === 'husky') {
			const chestMark = body ? Math.max(ramp(0.55 - p[1], 0, 0.2), ramp(p[2], 0.12, 0.42) * ramp(0.34 - Math.abs(p[0]), 0, 0.14) * ramp(1.7 - p[1], 0, 0.2)) : 0;
			const lower = face && spec.pat === 'husky' ? ramp(0.06 - p[1], 0, 0.16) : 0;
			col = mix(col, white, Math.max(chestMark, blazeMark, muzzleMark, lower));
		} else if (spec.pat === 'sable') {
			col = mix(col, darkMask, ramp(-p[2], 0, 0.5) * ramp(p[1], 0.5, 1.2) * 0.6);
		} else if (spec.pat === 'tricolor') {
			if (berneseTri) {
				// Bernese Mountain Dog: jet-black coat, rich rust-tan leg/chest points, crisp white chest cross, paws & facial blaze.
				const low = body ? ramp(0.5 - p[1], 0, 0.12) * ramp(p[2], 0.05, 0.45) : 0;
				const whBody = body ? Math.max(ramp(p[2], 0.18, 0.44) * ramp(0.24 - Math.abs(p[0]), 0, 0.09) * ramp(1.45 - p[1], 0, 0.2), ramp(0.24 - p[1], 0, 0.07)) : 0;
				col = mix(darkMask, tanPt, low);
				col = mix(col, white, body ? whBody : Math.max(blazeMark * 1.15, muzzleMark * 0.92));
			} else if (terrierTri) {
				// Fox Terrier tricolor: predominantly crisp white body with dark/tan head & saddle patches.
				const patchBlk = ramp(wave(5.2, 4.4, 4.8), 0.32, 0.56);
				col = body ? mix(white, darkMask, patchBlk * 0.92) : mix(white, mix(tanPt, darkMask, ramp(p[1], 0.06, 0.22)), ramp(Math.abs(p[0]), 0.1, 0.24));
			} else {
				// Hound tricolor (Beagle, Basset, Foxhound, Harrier): chestnut-tan head/shoulders, black saddle, white chest/belly/legs & blaze.
				const saddle = body ? Math.max(ramp(-p[2], -0.1, 0.22), ramp(Math.abs(p[0]), 0.26, 0.42) * ramp(0.28 - p[2], 0, 0.14)) * ramp(p[1], 0.45, 0.95) : 0;
				const whBody = body ? Math.max(ramp(p[2], 0.16, 0.42) * ramp(0.28 - Math.abs(p[0]), 0, 0.1) * ramp(1.45 - p[1], 0, 0.2), ramp(0.32 - p[1], 0, 0.1)) : 0;
				col = mix(tanPt, darkMask, saddle * 0.95);
				col = mix(col, white, body ? whBody : Math.max(blazeMark * 1.1, muzzleMark * 0.95));
			}
		} else if (spec.pat === 'tanpoints') {
			const low = body ? ramp(0.46 - p[1], 0, 0.12) * ramp(p[2], 0.08, 0.45) : 0;
			col = mix(col, tanPt, low);
		} else if (spec.pat === 'saddle') {
			const back = Math.max(ramp(-p[2], -0.15, 0.2), ramp(Math.abs(p[0]), 0.28, 0.44) * ramp(0.32 - p[2], 0, 0.16)) * ramp(p[1], 0.44, 0.92);
			col = mix(col, patchCol || darkMask, back * 0.94);
		} else if (spec.pat === 'mask') {
			return col;
		} else if (patchCol) {
			const spot = ramp(Math.sin(p[0] * 5.6 + 1.1) * Math.sin(p[1] * 4.8 + 0.5) + Math.sin(p[2] * 6.4), 0.22, 0.52);
			col = mix(col, patchCol, spot * 0.92);
		}
		return col;
	};
	const m = {};

	const dims = grown ? { ...standDims(raw, false), ...back } : null, frameJ = grown ? standBody(dims, { cat: false }) : null;
	const solidSingle = !max && !hasSecondary && (spec.pat === 'solid' || spec.pat === 'chest' || !spec.pat);
	const plainChest = solidSingle || ['spots', 'merle', 'blenheim', 'tanpoints', 'tricolor'].includes(spec.pat) || (spec.noBlaze && !paler);
	const darkPigment = !max && (c1 === 1 || ['tanpoints', 'mask', 'saddle'].includes(spec.pat) || spec.nose === '#1a1615');
	const padCol = colour(max ? '#b06a66' : darkPigment ? '#2f2523' : '#a86560');
	const nailHex = max ? '#9b7c5c' : (c1 === 7 || c1 === 5 || (c1 === 4 && !darkPigment)) ? '#c2ab8a' : '#251e1b';
	const shortNails = !max && (spec.coat === 'long' && (spec.topknot || spec.silky));
	const standPaws = frameJ ? [...frameJ.bodyPaws, ...frameJ.frontPaw] : [];
	const ridge = ([x,y,z]) => {
		if (name !== 'Rhodesian Ridgeback' || !grown || y < dims.legH + 0.82*dims.depth) return 0;
		const t = z / dims.long + 0.35;
		const width = dims.wide * (0.06 + 0.28*t);
		return ramp(t,0,0.08) * ramp(0.55-t,0,0.05) * ramp(width-Math.abs(x),0,0.025);
	};
	const paintStanding = (p) => {
		const z = zones(p, dims);
		let col = ['spots', 'merle', 'blenheim', 'brindle'].includes(spec.pat) || !spec.pat || spec.pat === 'solid' || spec.pat === 'chest' ? patch(p, fur, 0) : fur;
		if (spec.pat === 'bicolor' || spec.pat === 'husky') col = mix(col, white, Math.max(z.low, z.chest, spec.pat === 'husky' ? z.belly : 0));
		if (spec.pat === 'tanpoints') col = mix(col, tanPt, z.low);
		if (spec.pat === 'tricolor') {
			if (berneseTri) col = mix(mix(darkMask, tanPt, ramp(dims.legH * 0.72 - p[1], 0, 0.14)), white, Math.max(ramp(dims.legH * 0.24 - p[1], 0, 0.07), z.chest));
			else if (terrierTri) col = mix(white, darkMask, ramp(Math.sin(p[0] * 5.2 + 1.1) * Math.sin(p[1] * 4.4 + 0.5) + Math.sin(p[2] * 4.8), 0.34, 0.58) * 0.92);
			else col = mix(mix(tanPt, darkMask, z.back * 0.96), white, Math.max(ramp(dims.legH * 0.34 - p[1], 0, 0.09), z.chest, z.belly * 0.85));
		}
		if (spec.pat === 'saddle') col = mix(col, patchCol || darkMask, z.back * 0.94);
		if (spec.pat === 'sable') col = shiba ? mix(col, white, Math.max(z.chest, z.belly * 0.85, ramp(dims.legH * 0.42 - p[1], 0, 0.12) * 0.7)) : mix(col, darkMask, z.back * 0.6);
		if (!plainChest) col = mix(mix(col, pale, z.chest * 0.8), pale, z.low * (spec.noBlaze ? 0 : 1));
		col = mix(col, darkMask, 0.24 * ridge(p));
		const wrapped = under(p);
		const pad = pawPad(p, standPaws, false);
		return { c: mix(col, padCol, pad * 1.4), fur: wrapped || pad > 0.25 || spec.coat === 'hairless' ? 0 : p[1] < 0.2 ? 0.014 : size < 0.2 ? 0.016 : 0.032 };
	};
	const deep = spec.chest || 1, waist = 1 - (spec.tuck || 0) * 0.2, rise = ((spec.neck || 1) - 1) * 0.55;
	const fold = (field, amount, low) => (amount ? (x, y, z) => field(x, y, z) + (y > low ? Math.sin(y * 34 + Math.sin(x * 9) * 1.5) * 0.0055 * amount : 0) : field);
	const torso = melt(0.22, egg([0, 0.86, -0.3], [0.56 * waist, 0.76, 0.55 * waist]), egg([0, 1.18, 0.02], [0.47 * deep, 0.6 * deep, 0.43 * deep]), limb([0, 1.3, -0.04], [0, 1.95 + rise, 0.08], 0.35, 0.3));
	const hindToes = (s) => [-0.088, 0, 0.088].map((x) => limb([s * 0.6 + x, 0.28, 0.42], [s * 0.6 + x, 0.02, 0.56], 0.015));
	const hind = [-1, 1].map((s) => carve(melt(0.09,
		egg([s * 0.47, 0.45, -0.22], [0.34, 0.47, 0.52]),
		limb([s * 0.55, 0.36, -0.14], [s * 0.6, 0.16, 0.06], 0.125, 0.105),
		egg([s * 0.6, 0.13, 0.22], [0.2, 0.13, 0.32])), 0.016, ...hindToes(s)));
	const front = (s) => melt(0.11,
		limb([s * 0.25, 1.05, 0.2], [s * 0.3, 0.25, 0.6], 0.2, 0.15),
		ball([s * 0.21, 0.32, 0.54], 0.036), // subtle medial front dewclaw nub
		egg([s * 0.31, 0.15, 0.73], [0.23, 0.16, 0.27]));
	// 3 carved grooves = 4 weight-bearing canine toes.
	const toes = (s) => [-0.102, 0, 0.102].map((x) => limb([s * 0.31 + x, 0.34, 0.89], [s * 0.31 + x, 0.02, 1.03], 0.017));
	const seatedFrontPaws = [-1, 1].map((s) => ({ x: s * 0.31, y: 0.15, z: 0.73, rx: 0.23, ry: 0.16, rz: 0.27, s, front: true }));
	const seatedHindPaws = [-1, 1].map((s) => ({ x: s * 0.6, y: 0.13, z: 0.22, rx: 0.2, ry: 0.13, rz: 0.32, s, front: false }));
	const seatedAllPaws = [...seatedFrontPaws, ...seatedHindPaws];
	const serious = Number(health) === 3;
	const mid = grown ? dims.legH * (serious ? 0.42 : 0.4) : 0.52, half = grown ? dims.legH * (serious ? 0.17 : 0.13) : serious ? 0.19 : 0.16;
	const wrapAt = cuff(grown ? frameJ.wrap(serious) : limb([-0.27, 0.72, 0.36], [-0.30, 0.34, 0.58], 0.215, 0.2), mid, half);
	const under = (p, gap = 0.02) => Number(health) >= 2 && wrapAt(p[0], p[1], p[2]) < gap;
	const paintBody = (p) => {
		const solid = solidSingle || (spec.noBlaze && !paler);
		const chest = (['spots', 'merle', 'blenheim', 'tanpoints', 'tricolor'].includes(spec.pat) || solidSingle ? 0 : solid ? 0.22 : 0.8) * ramp(p[2], 0.02, 0.4) * ramp(0.42 - Math.abs(p[0]), 0, 0.2);
		const sock = (['spots', 'merle', 'blenheim', 'tanpoints', 'tricolor'].includes(spec.pat) || solid ? 0 : 1) * ramp(0.42 - p[1], 0, 0.14) * ramp(p[2], 0.3, 0.5);
		const paw = p[1] < 0.3 && p[2] > 0.55;
		const pad = pawPad(p, seatedAllPaws, false);
		return { c: mix(mix(mix(patch(p, fur), pale, chest), pale, sock), padCol, pad * 1.45), fur: pad > 0.25 || spec.coat === 'hairless' ? 0 : paw ? 0.018 : size < 0.2 ? 0.016 : 0.034 };
	};
	m.body = grown ? sculptStanding(back.folds ? fold(frameJ.body, 2, dims.legH) : frameJ.body, frameJ.bounds, paintStanding)
		: shape(sculpt(fold(carve(melt(0.14, torso, ...hind, front(-1)), 0.018, ...toes(-1)), spec.wrinkle, 1.2), [-0.95, -0.09, -1], [0.95, 2.1 + Math.max(0, rise), 1.1], 0.033, paintBody), spec, HIP);
	if (Number(health) >= 2) {
		const dressing = grown ? sculpt(wrapAt, ...frameJ.wrapBounds, 0.01, (p) => {
			const band = Math.abs(p[1] - mid) < 0.028;
			const vert = Math.abs(p[1] - mid) < 0.078 && (Math.abs(p[2] - frameJ.wrapZ) < 0.024 && p[0] < -frameJ.legX - 0.03 || Math.abs(p[0] + frameJ.legX) < 0.024 && p[2] > frameJ.wrapZ + 0.03);
			return { c: colour(band || vert ? '#d94d3a' : '#f7f3e9'), fur: 0 };
		}) : shape(sculpt(wrapAt, [-0.58, 0.16, 0.12], [-0.02, 0.96, 0.84], 0.011, (p) => {
			const band = Math.abs(p[1] - mid) < 0.028 && p[2] > 0.44;
			const vert = Math.abs(p[0] + 0.285) < 0.025 && Math.abs(p[1] - mid) < 0.078 && p[2] > 0.48;
			return { c: colour(vert || band ? '#d94d3a' : '#f7f3e9'), fur: 0 };
		}), spec, HIP);
		m.bandage = wound(dressing);
	}
	const crested = spec.coat === 'hairless';
	const socks = ([x,y,z]) => {
		if (y < 0.085 || y > (grown ? dims.legH * 0.38 : 0.36)) return null;
		if (!grown && z < 0.06 && Math.abs(x) < 0.33) return null;
		if (under([x, y, z], 0.015)) return null;
		return { len: 0.12 / size, width: 0.024, wave: 0.012, comb: [x*0.35,-1,-0.1], tip: 0.09 };
	};
	const coat = (p) => {
		if (size < 0.2 || under(p, 0.015)) return null;
		if (p[1] > 0.3 && p[2] > 0.2 && under(p, 0.22)) return { len: p[1] > mid ? 0.1 : 0.13, width: 0.036, wave: 0.02, comb: [0, -1, 0.3] };
		if (p[1] < 0.34 || (p[2] > 0.55 && p[1] < 0.55)) return null;
		if (max && p[2] > 0 && p[1] > 0.8 && (p[1] > 1.5 || (0.95 - p[1]) * 0.62 + Math.abs(p[0]) * 0.62 < 0.1)) return null;
		const neck = 1 - ramp(p[1], 1.45, 1.8) * (spec.ruff ? 0.15 : 0.55);
		const chest = ramp(p[2], 0, 0.3) * ramp(p[1], 0.7, 1.1);
		const ruffMul = spec.ruff && p[1] > 1.1 ? spec.ruff : 1;
		return { len: (0.26 + chest * 0.22) * neck * ruffMul, width: 0.054, wave: 0.048 + chest * 0.03, comb: [p[0] * (0.25 + chest * 0.6), -1, -0.1], lift: 0.2 + chest * 0.12 };
	};
	const coatStanding = (p) => {
		if (ridge(p) > 0.3) return { len: 0.22, width: 0.035, wave: 0.008, comb: [0,0.15,1], lift: 0.1 };
		if (size < 0.2 || p[1] < 0.22) return null;
		if (under(p, 0.015)) return null;
		if (under([p[0], p[1] - 0.18, p[2]], 0.03)) return { len: 0.07, width: 0.032, wave: 0.014, comb: [0, -1, 0], lift: 0.1 };
		const leg = p[1] < dims.legH * 0.85, ruff = spec.ruff && p[2] > dims.long * 0.2 && p[1] > dims.legH + dims.depth * 0.6 ? spec.ruff : 1;
		const len = (leg ? (spec.feather && p[2] < dims.long * 0.25 ? 0.24: 0.13) : p[2] > dims.long * 0.34 ? 0.32 : 0.3) * ruff;
		return { len, width: leg ? 0.034 : 0.048, wave: leg ? 0.02 : 0.04, comb: [p[0] * 0.3, -0.75, -0.55], lift: 0.14 };
	};
	m.bodyLocks = grow(m.body, 160, crested ? socks : grown ? coatStanding : coat);
	await pause();
	m.paw = grown ? sculptStanding(frameJ.paw, frameJ.pawBounds, paintStanding, 0.021)
		: shape(sculpt(carve(front(1), 0.018, ...toes(1)), [0, -0.09, -0.02], [0.62, 1.3, 1.1], 0.025, paintBody), spec, HIP);
	m.pawLocks = grow(m.paw, 130, crested ? socks : grown ? coatStanding : (p) => (p[1] < 0.42 || p[1] > 1.0 ? null : { len: 0.18, width: 0.038, wave: 0.028, comb: [0, -1, 0.3] }));
	const mapSeat = grown ? null : (v) => moved(v, spec, HIP);
	m.bodyNails = buildClaws(grown ? frameJ.bodyPaws : [seatedFrontPaws[0], ...seatedHindPaws], { isCat: false, hex: nailHex, short: shortNails, map: mapSeat });
	m.pawNails = buildClaws(grown ? frameJ.frontPaw : [seatedFrontPaws[1]], { isCat: false, hex: nailHex, short: shortNails, map: mapSeat });
	await pause();

	const sn = spec.snout || 1, sw = spec.skullW || 1, cw = spec.cheekW || 1;
	const [wk, hk] = form.skull, [root, end] = form.bridge, [tipW, tipH] = form.tip, mw = tipW / 0.35;
	const skullParts = [
		egg([0, 0.08, -0.02], [0.57 * sw * wk, 0.54 * hk, 0.5]),
		egg([-0.24 * sw * cw * wk, -0.16, 0.2], [0.29 * cw * wk, 0.26, 0.28]), egg([0.24 * sw * cw * wk, -0.16, 0.2], [0.29 * cw * wk, 0.26, 0.28]),
		limb([0, form.drop, 0.36], [0, -0.09 + (root - end) * 0.5, 0.72 * sn], root * Math.min(cw, 1.05), end * cw),
		egg([0, -0.17 - (form.jowl === 1 ? 0.04 : 0), 0.6 * sn], [tipW * Math.min(cw, 1.1), tipH, 0.32 * sn]),
		ball([-0.21, 0.19, 0.36], form.stop), ball([0.21, 0.19, 0.36], form.stop),
	];
	if (form.jowl) for (const s of [-1, 1]) skullParts.push(egg([s * 0.2 * cw, -0.2 - 0.1 * form.jowl, 0.52 * sn], [0.15 * cw, 0.08 + 0.1 * form.jowl, 0.19]));
	if (form.dome) skullParts.push(egg([0, 0.3 + 0.08 * form.dome, -0.04], [0.33 * sw, 0.22 * form.dome + 0.06, 0.34]));
	if (spec.crown) skullParts.push(egg([0, 0.44, 0.06], [0.42, 0.26, 0.36]));
	if (spec.topknot) skullParts.push(egg([0, 0.5, 0.14], [0.22, 0.18, 0.22]));
	const skull = melt(0.16, ...skullParts);
	const head = carve(fold(skull, spec.wrinkle, -0.2), 0.04, // The sockets open forwards, so a brow, cheek or muzzle does not cover the eyes.
		...[-0.22, 0.22].map((x) => (max ? egg([x, 0.05, 0.54], [0.115, 0.1, 0.11]) : egg([x, 0.06, 0.61], [0.12 * eyeK, 0.11 * eyeK, 0.2]))), egg([0, -0.385, 0.76 * sn], [0.26, 0.12, 0.27 * sn]));
	const wide = Math.max(1, sw, cw);
	m.head = sculpt(head, [-0.78 * wide, -0.6, -0.6], [0.78 * wide, 0.78, Math.max(1.05, 1.1 * sn)], 0.024, (p) => {
		const muzzle = near(p, [0, -0.22, 0.72 * sn], 0.31, 0.18);
		const brow = Math.max(near(p, [-0.23, 0.25, 0.46], 0.07, 0.06), near(p, [0.23, 0.25, 0.46], 0.07, 0.06));
		const blaze = spec.noBlaze || solidSingle ? 0 : ramp(0.085 - Math.abs(p[0]), 0, 0.06) * ramp(p[2], 0.15, 0.35) * ramp(p[1], -0.05, 0.12);
		const lips = near(p, [0, -0.40, 0.66 * sn], 0.085, 0.035);
		const face = ramp(p[2], 0.2, 0.55);
		const seniorDust = senior ? Math.max(muzzle * 0.82, brow * 0.72, near(p, [0, -0.32, 0.56 * sn], 0.22, 0.12) * 0.75) : 0;
		const solidHead = solidSingle || (spec.noBlaze && !paler);
		const paleMix = spec.pat === 'mask' ? 0 : solidSingle ? 0 : solidHead ? muzzle * 0.24 : muzzle;
		let baseCol = mix(patch(p, fur, 1), pale, Math.max(paleMix, max || spec.pat === 'tanpoints' || spec.pat === 'tricolor' ? brow : 0, blaze * 0.8));
		if (spec.pat === 'mask') {
			const maskZ = spec.isBrachy ? 0.54 * sn + 0.12 : 0.74 * sn;
			const snoutMask = near(p, [0, -0.13, maskZ], spec.isBrachy ? 0.34 : 0.28, 0.2);
			const bridge = ramp(0.19 - Math.abs(p[0]), 0, 0.09) * ramp(p[2], 0.24, 0.5) * ramp(p[1], -0.22, 0.24);
			baseCol = mix(baseCol, colour('#1b1615'), Math.max(snoutMask * 0.94, bridge * 0.72));
		}
		if (spec.pat === 'tanpoints' || berneseTri) {
			const cheeks = Math.max(near(p, [-0.26, -0.18, 0.42], 0.13, 0.08), near(p, [0.26, -0.18, 0.42], 0.13, 0.08));
			baseCol = mix(baseCol, tanPt, Math.max(brow * 1.15, (berneseTri ? 0 : muzzle * 0.72), cheeks * 0.9));
		}
		if (shiba) {
			// Shiba Inu urajiro: creamy-white cheeks, lower muzzle & jaw underside.
			const ura = Math.max(muzzle * 0.95, near(p, [-0.26, -0.18, 0.38], 0.16, 0.1), near(p, [0.26, -0.18, 0.38], 0.16, 0.1));
			baseCol = mix(baseCol, white, ura * 0.9);
		}
		const coated = mix(baseCol, frost, seniorDust);
		return { c: mix(coated, colour('#4a2318'), lips), fur: crested ? 0 : (spec.crown && p[1] > 0.24 ? 0.055 : size < 0.2 ? 0.015 : 0.034) * (1 - face * 0.7) + 0.011 };
	});
	m.headLocks = grow(m.head, spec.crown || spec.beard ? 400 : 300, (p) => {
		const isCrown = (spec.crown || spec.topknot) && p[1] > 0.28 && p[2] > -0.25;
		// Terrier beards & eyebrows (Schnauzer, Airedale, Scottie, Westie) cover lower muzzle sides & brow ridge.
		const isBeard = spec.beard && p[1] < -0.13 && p[2] > 0.22 && Math.abs(p[0]) < 0.42;
		const isBrow = spec.beard && p[1] > 0.09 && p[1] < 0.28 && p[2] > 0.32 && Math.abs(p[0]) > 0.1 && Math.abs(p[0]) < 0.34;
		if (size < 0.2 && !isCrown && !isBeard && !isBrow) return null;
		if (!isCrown && !isBeard && !isBrow && (p[2] > 0.36 || (p[2] > 0.2 && p[1] < 0.3 && Math.abs(p[0]) < 0.42))) return null;
		const low = ramp(0.1 - p[1], 0, 0.3);
		if (isCrown) return { len: (spec.topknot ? 0.15 : 0.19) / (spec.coat === 'hairless' ? size : 1), width: 0.03, wave: 0.032, comb: [p[0] * 0.4, 0.4, 0.5], tip: 0.15 };
		if (isBeard) return { len: (size < 0.2 ? 0.14 / size : 0.2), width: 0.025, wave: 0.016, comb: [p[0] * 0.35, -1, 0.55], tip: 0.12 };
		if (isBrow) return { len: (size < 0.2 ? 0.1 / size : 0.14), width: 0.02, wave: 0.01, comb: [p[0] * 0.3, 0.2, 1], tip: 0.1 };
		return { len: (grown ? .24 : .16) + low * 0.08, width: grown ? .032 : .019, wave: 0.008 + low * 0.02, comb: [p[0] * 0.7, -0.45, -1], tip: 0.1 };
	});
	await pause();
	const out = (x, y) => { let z = 1.1 * Math.max(1, sn); while (z > 0.25 && head(x, y, z) > 0.008) z -= 0.004; return [x, y, z + 0.012]; };
	const sx = 0.85 + 0.15 * sn;
	const lip = (s) => [[0, -0.268], [0.09, -0.296], [0.18, -0.284], [0.245, -0.236], [0.28, -0.172]]
		.map(([x, y]) => out(s * x * sx, y)).reduce((all, p, i, pts) => (i ? [...all, limb(pts[i - 1], p, 0.0105)] : all), []);
	m.smile = sculpt(melt(0.01, ...lip(-1), ...lip(1)), [-0.36, -0.37, 0.22], [0.36, -0.11, 1.05 * Math.max(1, sn) + 0.03], 0.007, plain('#3a1710'));
	m.mouth = sculpt(egg([0, -0.305, 0.63], [0.265, 0.09, 0.23]), [-0.31, -0.43, 0.36], [0.31, -0.18, 0.9], 0.016, plain('#4a1c18'));
	m.jaw = sculpt(melt(0.08, egg([0, -0.11, 0.34], [0.21, 0.09, 0.24]), egg([0, -0.11, 0.46], [0.14, 0.065, 0.12])), [-0.27, -0.27, 0.04], [0.27, -0.0, 0.7], 0.018, plain(paleHex, 0.012));
	m.tongue = sculpt(carve(melt(0.04, egg([0, -0.07, 0.52], [0.155, 0.048, 0.19]), egg([0, -0.11, 0.65], [0.125, 0.042, 0.095])), 0.02, limb([0, -0.028, 0.36], [0, -0.07, 0.82], 0.013)),
		[-0.19, -0.19, 0.3], [0.19, 0.01, 0.82], 0.014, plain(blueTongue ? '#3c364f' : '#e5767c'));
	// A breed with its own muzzle shape carries the nose on the surface of it.
	if (dogHead(name) !== dogHead('')) m.noseZ = out(0, -0.075)[2] + 0.02;
	// A flat face has a shorter mouth, so the lower jaw stays behind the muzzle.
	for (const part of [m.mouth, m.jaw, m.tongue]) for (let i = 0; i < part.pos.length; i += 3) {
		part.pos[i] *= Math.min(1, mw);
		part.pos[i + 2] *= Math.min(1, sn);
	}
	m.nose = sculpt(carve(melt(0.05, egg([0, 0, 0], [0.13, 0.085, 0.085]), egg([0, -0.035, 0.015], [0.07, 0.07, 0.065])), 0.015,
		ball([-0.075, 0.005, 0.09], 0.028), ball([0.075, 0.005, 0.09], 0.028), limb([0, -0.06, 0.09], [0, -0.14, 0.05], 0.008)),
	[-0.16, -0.14, -0.11], [0.16, 0.11, 0.12], 0.011, plain(spec.nose || '#3a1f16'));
	m.eye = sculpt(ball([0, 0, 0], 0.092), [-0.11, -0.11, -0.11], [0.11, 0.11, 0.11], 0.011, (p) => {
		const ring = ramp(p[2], 0.044, 0.068);
		const iris = mix(colour('#3e1808'), colour(spec.eye || '#8f4514'), ring * (0.7 + 0.3 * ramp(-p[1], -0.05, 0.05)));
		return { c: p[2] > 0.074 ? colour('#080402') : p[2] > 0.044 ? iris : colour('#241007') };
	});
	m.glint = sculpt(ball([0, 0, 0], 0.021), [-0.03, -0.03, -0.03], [0.03, 0.03, 0.03], 0.006, plain('#ffffff'));
	m.glintSm = sculpt(ball([0, 0, 0], 0.010), [-0.02, -0.02, -0.02], [0.02, 0.02, 0.02], 0.005, plain('#fff5e6'));
	m.lid = sculpt(carve(ball([0, 0, 0], 0.106), 0.008, ball([0, 0, 0], 0.096), egg([0, -0.2, 0], [0.3, 0.2, 0.3])),
		[-0.13, -0.03, -0.13], [0.13, 0.13, 0.13], 0.008, (p) => ({ c: p[1] < 0.02 ? colour('#3a1a0c') : mix(fur, pale, 0.45) }));

	const arc = [-1, -0.5, 0, 0.5, 1].map((u) => [u * 0.082, 0.015 - u * u * 0.042, 0.084 - u * u * 0.03]);
	m.shut = sculpt(melt(0.01, ...[0, 1, 2, 3].map((i) => limb(arc[i], arc[i + 1], 0.012))), [-0.11, -0.06, 0.03], [0.11, 0.04, 0.12], 0.007, plain('#261108'));
	m.cover = sculpt(egg([0, 0, 0], [0.108, 0.098, 0.082]), [-0.13, -0.12, -0.1], [0.13, 0.12, 0.1], 0.012, () => ({ c: mix(fur, pale, 0.4), fur: 0.012 }));

	const eLen = spec.earLen || 1, eW = spec.earW || 1;
	const earShape = (s) => {
		if (pointy) {
			const tipR = spec.earRaw === 'bat' ? (/French Bulldog/.test(name) ? 0.125 : 0.068) : /Chow Chow/.test(name) ? 0.085 : 0.032;
			const cone = melt(0.06, limb([0, -0.02, 0], [s * 0.08, 0.48 * eLen, 0.02], 0.22 * eW, tipR), egg([0, -0.02, 0], [0.19 * eW, 0.12, 0.13]));
			const inner = limb([s * 0.01, 0.04, 0], [s * 0.065, 0.36 * eLen, 0], 0.12 * eW, 0.01);
			return carve((x, y, z) => cone(x, y, z * 1.75) / 1.35, 0.022, (x, y, z) => inner(x, y, (z - 0.13) * 1.3));
		}
		if (spec.earRaw === 'button') {
			// Button ears (Pug, Shar Pei, Jack Russell): full, smooth triangular flap folded cleanly forward & down against the cheek.
			const flap = melt(0.075,
				egg([s * 0.06, 0.04, 0.01], [0.16 * eW, 0.11, 0.12]),
				limb([s * 0.04, 0.05, 0.02], [s * 0.16, -0.02, 0.09], 0.145 * eW, 0.135 * eW),
				limb([s * 0.16, -0.02, 0.09], [s * 0.20, -0.38 * eLen, 0.22], 0.145 * eW, 0.072 * eW));
			return (x, y, z) => flap(x, y, z * 1.15) / 1.08;
		}
		if (spec.earRaw === 'rose') {
			// Rose ears (English Bulldog, Greyhound, Whippet, Pit Bull, Staffy): sleek ear folded BACK & OUT along the side of the head.
			const rose = melt(0.05, limb([0, -0.01, 0], [s * 0.14, 0.04, -0.08], 0.12 * eW, 0.1 * eW), limb([s * 0.14, 0.04, -0.08], [s * 0.22, -0.18 * eLen, -0.22], 0.1 * eW, 0.04));
			return (x, y, z) => rose(x, y, z * 1.25) / 1.12;
		}
		if (earKind === 'semi') {
			const fold = melt(0.08, limb([0, -0.02, 0], [s * 0.08, 0.18, 0.02], 0.16, 0.12), limb([s * 0.08, 0.18, 0.02], [s * 0.24, -0.14, 0.15], 0.125, 0.05));
			return (x, y, z) => fold(x, y, z * 1.35) / 1.15;
		}
		const shape = melt(0.14, egg([s * 0.02, -0.08, 0], [0.19, 0.19, 0.13]), egg([s * 0.1, -0.42 * eLen, 0.07], [0.25, 0.44 * eLen, 0.12]), egg([s * 0.04, -0.76 * eLen, 0.13], [0.17, 0.21 * eLen, 0.1]));
		return (x, y, z) => shape(x, y, z) + Math.sin(y * 17 + x * 9 + z * 6) * 0.012;
	};
	for (const s of [-1, 1]) {
		const bounds = pointy ? [[-0.4, -0.22, -0.18], [0.4, Math.max(0.72, 0.56 * eLen), 0.18]] : [[-0.36 + s * 0.1, -1.4, -0.36], [0.36 + s * 0.1, 0.28, 0.34]];
		const innerCol = spec.pat === 'mask' ? mix(fur, darkMask, 0.35) : colour('#eab0a4');
		const earTone = houndTri ? tanPt : berneseTri ? darkMask : ear;
		m[s < 0 ? 'earL' : 'earR'] = sculpt(earShape(s), bounds[0], bounds[1], pointy ? 0.018 : 0.024,
			(p) => ({ c: pointy && p[2] > 0.02 && p[1] > 0.02 ? mix(earTone, innerCol, 0.72) : mix(earTone, spec.pat === 'mask' || berneseTri ? darkMask : houndTri ? tanPt : fur, ramp(p[1], -0.28, 0.02)), fur: pointy ? 0.018 : size < 0.2 ? 0.014 : 0.034 }));
		const fringe = spec.earRaw === 'butterfly' ? 2.6 : spec.feather ? 1.9 : 1;
		m[s < 0 ? 'earLocksL' : 'earLocksR'] = grow(m[s < 0 ? 'earL' : 'earR'], pointy ? (spec.earRaw === 'butterfly' ? 280 : 160) : 340,
			(p) => (size < 0.2 ? null : pointy ? (p[2] > 0.01 && spec.earRaw !== 'butterfly' ? null : { len: 0.11 * fringe, width: 0.032, wave: 0.014, comb: [spec.earRaw === 'butterfly' ? s * 0.5 : 0, -1, -0.3], lift: 0.06, tip: 0.1 })
				: p[1] > 0.14 ? null : { len: (0.17 + ramp(-p[1], 0.2, 0.6) * 0.06) * fringe, width: 0.055, wave: 0.02, comb: [0, -1, 0], lift: 0.07, tip: 0.15 }));
	}
	m.eyeK = eyeK;
	m.earTop = pointy ? 0.44 + 0.52 * eLen : 0.6;
	m.pointy = pointy ? eLen : 0; // how tall upright ears stand, for framing
	m.earSpread = spec.earRaw === 'butterfly' ? 0.58 : spec.earRaw === 'bat' && /Chihuahua/.test(name) ? 0.36 : 0.18;
	m.semi = earKind === 'semi';
	m.crown = !!(spec.crown || spec.topknot);
	m.snout = sn;
	m.bScale = [1, 1, 1];
	m.headK = spec.headK || 1;
	m.head0 = moved([0, HEAD[1] + rise * 0.6, HEAD[2]], spec, HIP);
	m.shoulder = moved([0.25, 1.05, 0.2], spec, HIP);
	m.rump = moved([-0.3, 0.3, -0.58], spec, HIP);
	m.tall = m.head0[1] / HEAD[1];
	if (max) m.headK = 0.9;
	if (grown) {
		m.standing = true;
		const adultRatio = Number(age) >= 12 ? 0.94 : 1.04;
		m.headK = (raw.size === 1 ? 0.70 : raw.size === 4 ? 0.59 : 0.64) * adultRatio * (spec.headK || 1);
		m.head0 = [0, frameJ.neckEnd[1] + 0.14 * m.headK, frameJ.neckEnd[2] + 0.16 * m.headK];
		m.shoulder = frameJ.shoulder;
		m.rump = frameJ.rump;
	}
	await pause();
	// [path, root radius, tip radius] for each kind of tail; the default hangs out and lifts at the end.
	const otter = [[[0, 0, 0], [-0.4, -0.12, -0.28], [-0.82, -0.08, -0.14], [-1.02, 0.14, 0.12]], spec.tail === 'otter' ? 0.21 : 0.17, 0.08];
	let [curve, thick, tip] = {
		sabre: [[[0, 0, 0], [-0.38, -0.02, -0.26], [-0.7, 0.2, -0.2], [-0.82, 0.55, -0.02]], 0.15, 0.06],
		curl: [[[0, 0, 0], [-0.3, 0.32, -0.22], [-0.2, 0.66, -0.04], [0.08, 0.56, 0.14]], 0.17, 0.1],
		whip: [[[0, 0, 0], [-0.44, -0.16, -0.24], [-0.9, -0.14, -0.1], [-1.2, 0.02, 0.14]], 0.09, 0.025],
		bob: [[[0, 0, 0], [-0.14, 0.02, -0.08], [-0.22, 0.05, -0.08], [-0.28, 0.08, -0.06]], 0.15, 0.1],
		screw: [[[0, 0, 0], [-0.16, 0.12, -0.14], [-0.04, 0.2, -0.18], [0.02, 0.1, -0.12]], 0.1, 0.05],
		brush: [otter[0], 0.22, 0.12],
		plume: [[[0, 0, 0], [-0.32, 0.28, -0.22], [-0.26, 0.64, -0.04], [0.04, 0.68, 0.18]], 0.16, 0.1],
		pom: [[[0, 0, 0], [-0.22, 0.24, -0.2], [-0.38, 0.44, -0.24], [-0.46, 0.62, -0.2]], 0.085, 0.07],
	}[spec.tail] || otter;
	if (grown) {
		const hang = {
			sabre: houndTri
				? [[0, 0.12, -0.26], [0, 0.42, -0.44], [0, 0.72, -0.4], 0.13, 0.055] // merry hound flag tail (Beagle, Basset, Foxhound)
				: [[0, -0.14, -0.3], [0, -0.36, -0.54], [0, -0.62, -0.68], 0.17, 0.05],
			curl: [[0, 0.3, -0.2], [0, 0.54, 0.02], [0, 0.38, 0.24], 0.15, 0.09],
			whip: [[0, -0.34, -0.24], [0, -0.64, -0.4], [0, -0.68, -0.7], 0.078, 0.028],
			bob: [[0, 0.06, -0.08], [0, 0.11, -0.13], [0, 0.17, -0.16], 0.13, 0.09],
			screw: [[0, 0.16, -0.14], [0.09, 0.24, -0.02], [0, 0.14, 0.08], 0.095, 0.055],
			brush: [[0, 0.12, -0.34], [0, 0.34, -0.58], [0, 0.52, -0.42], 0.18, 0.1],
			plume: [[0, 0.36, -0.2], [0, 0.55, 0.08], [0, 0.48, 0.42], 0.16, 0.1],
			pom: [[0, 0.16, -0.16], [0, 0.34, -0.26], [0, 0.52, -0.3], 0.08, 0.07],
		}[spec.tail] || [[0, -0.1, -0.3], [0, -0.3, -0.56], [0, -0.55, -0.72], spec.tail === 'otter' ? 0.2 : 0.17, 0.05];
		const reach = ['bob', 'screw', 'pom', 'curl'].includes(spec.tail) ? 1 : clamp(Math.max(dims.legH / 0.8, dims.long / 1.25), 0.85, 1.55);
		curve.splice(0, 4, [0, 0, 0], ...hang.slice(0, 3).map((p) => p.map((v) => v * reach)));
		[thick, tip] = hang.slice(3);
	}
	if (name === 'Pug') {
		curve.splice(0, curve.length, [0,0,0]);
		for (let i=0; i<=12; i++) {
			const a = i * Math.PI / 5, r = 0.19 - i * 0.01;
			curve.push([-0.11 - i*0.009, 0.2 - r*Math.cos(a), -0.04-r*Math.sin(a)]);
		}
		thick = 0.087;
		tip = 0.035;
	}
	if (curve.length < 6) curve = smooth(curve);
	const radius = i => thick + (tip-thick)*i/(curve.length-1);
	const tailParts = curve.slice(1).map((p,i) => limb(curve[i],p,radius(i),radius(i+1)));
	if (spec.tail === 'pom') tailParts.push(ball(curve.at(-1), 0.22));
	const lo = [0, 1, 2].map((i) => Math.min(...curve.map((p) => p[i])) - 0.3), hi = [0, 1, 2].map((i) => Math.max(...curve.map((p) => p[i])) + 0.3);
	m.tail = sculpt(melt(0.08, ...tailParts), lo, hi, 0.032, (p) => {
		if (houndTri || berneseTri) {
			const whiteTip = grown ? (houndTri ? ramp(p[1], 0.35, 0.62) : ramp(-p[2], 0.45, 0.72)) : ramp(-p[0], 0.52, 0.85);
			return { c: mix(darkMask, white, whiteTip), fur: size < 0.2 ? 0.018 : 0.05 };
		}
		if (terrierTri) return { c: white, fur: size < 0.2 ? 0.018 : 0.05 };
		return { c: spec.noBlaze && !paler ? patch([p[0] - 0.3, p[1] + 0.3, p[2] - 0.6], fur, 2) : mix(fur, pale, spec.tail === 'whip' ? 0 : ramp(-p[0], 0.55, 1.05)), fur: size < 0.2 ? 0.018 : 0.05 };
	});
	const flag = spec.tail === 'plume' || spec.feather;
	const bare = ['otter', 'whip', 'screw', 'pom'].includes(spec.tail) && !flag;
	m.tailLocks = grow(m.tail, 170, crested ? (p) => {
		const d = Math.hypot(...p);
		return d < 0.43 ? null : { len: 0.24 / size, width: 0.024, wave: 0.014, comb: [-0.3,-1,-0.18], tip: 0.1 };
	} : () => (bare || size < 0.2 ? null : { len: flag ? 0.36 : 0.23, width: 0.052, wave: 0.036, comb: grown ? [0, -1, -.6] : [-1, -0.25, 0], lift: 0.12 }));
	await pause();

	const hem = (x, y) => Math.max(y - 1.74, (0.95 - y) * 0.62 + Math.abs(x) * 0.62 - 0.015);
	const bib = (x, y, z) => Math.max(Math.abs(torso(x, y, z) - (0.165 + Math.max(0, 1.45 - y) * 0.17)) - 0.028, hem(x, y), 0.06 - z);
	const collar = (x, y, z) => len2(len2(x, (z - 0.08) * 1.05) - 0.43, y - 1.73 + (z - 0.08) * 0.22) - 0.062;
	m.scarf = sculpt(melt(0.05, bib, collar), [-0.74, 0.83, -0.45], [0.74, 1.95, 0.85], 0.022, plain('#2b6e52'));
	m.tag = sculpt(melt(0.012, egg([0, 1.56, 0.56], [0.065, 0.065, 0.022]), limb([0, 1.62, 0.55], [0, 1.67, 0.53], 0.014)),
		[-0.1, 1.46, 0.49], [0.1, 1.7, 0.62], 0.009, plain('#f0b636'));
	if (grown) {
		curve.length = 4;
		m.frame = outline(m);
	}
	await pause();
	if (Number(health) === 3 && !max) m.cone = buildCone(m.head, m.headLocks, grown, 0.36, 0.8,
		[-1, 1].flatMap((s) => [m[s < 0 ? 'earL' : 'earR'], m[s < 0 ? 'earLocksL' : 'earLocksR']].filter(Boolean).map((e) => [e, earAt(m, s, 0)])));
	if (m.cone && m.frame) m.frame = outline(m); // keep the cone in the picture
	return m;
}
const len2 = (a, b) => Math.hypot(a, b);

export function props() {
	const wall = [[0.34, 0.02], [0.52, 0.06], [0.46, 0.27], [0.39, 0.28], [0.3, 0.1], [0, 0.08]].map(([r, y]) => [r, y, 0]);
	const rings = wall.slice(1).map((b, i) => limb(wall[i], b, 0.036));
	const bowl = (x, y, z) => { const r = Math.hypot(x, z); return Math.min(...rings.map((f) => f(r, y, 0))); };
	const bone = melt(0.02, limb([-0.09, 0.15, 0.525], [0.09, 0.15, 0.525], 0.028), ball([-0.1, 0.18, 0.52], 0.038), ball([-0.1, 0.12, 0.52], 0.038), ball([0.1, 0.18, 0.52], 0.038), ball([0.1, 0.12, 0.52], 0.038));
	const fish = melt(0.02, egg([-0.02, 0.15, 0.525], [0.095, 0.048, 0.026]), limb([0.06, 0.15, 0.525], [0.125, 0.195, 0.52], 0.022), limb([0.06, 0.15, 0.525], [0.125, 0.105, 0.52], 0.022));
	return {
		bowl: sculpt(bowl, [-0.6, -0.03, -0.6], [0.6, 0.34, 0.6], 0.022, (p) => ({ c: mix(colour('#177d6d'), colour('#27a895'), ramp(p[1], 0.06, 0.28)) })),
		catBowl: sculpt(bowl, [-0.6, -0.03, -0.6], [0.6, 0.34, 0.6], 0.022, (p) => ({ c: mix(colour('#c94e2f'), colour('#eb7350'), ramp(p[1], 0.06, 0.28)) })),
		bone: sculpt(bone, [-0.16, 0.06, 0.46], [0.16, 0.24, 0.58], 0.012, plain('#fff4db')),
		fish: sculpt(fish, [-0.16, 0.06, 0.46], [0.18, 0.24, 0.58], 0.012, plain('#fff4db')),
		kibble: sculpt(egg([0, 0, 0], [0.075, 0.052, 0.062]), [-0.09, -0.07, -0.08], [0.09, 0.07, 0.08], 0.018, plain('#bd6222')),
		kibbleDark: sculpt(egg([0, 0, 0], [0.07, 0.048, 0.06]), [-0.09, -0.07, -0.08], [0.09, 0.07, 0.08], 0.018, plain('#873f12')),
		ball: sculpt(ball([0, 0, 0], 0.17), [-0.2, -0.2, -0.2], [0.2, 0.2, 0.2], 0.020, (p) => ({ c: colour(Math.abs(p[1] + p[0] * 0.4) < 0.038 ? '#fff3d4' : '#1fa064') })),
		floor: {
			pos: new Float32Array([-4, 0, -4, 4, 0, -4, 4, 0, 4, -4, 0, 4]), nrm: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
			col: new Float32Array(12), extra: new Float32Array(8), idx: new Uint32Array([0, 2, 1, 0, 3, 2]),
		},
	};
}

const HEAD = [0, 2.17, 0.2];
const earAt = (m, s, e) => m.pointy
	? place([s * 0.31, 0.44, -0.02], [e * -0.16, s * -0.16, s * (-(m.earSpread || 0.18) - e * 0.12)])
	: m.semi
		? place([s * 0.38, 0.38, 0], [e * -0.2, 0, s * (-0.06 + e * 0.25)])
		: place([s * 0.44, 0.34, 0], [e * -0.25, 0, s * (0.03 + e * 0.3)]);

export function dogParts(m, pose, scarf, young, size = 2) {
	const list = [];
	const add = (mesh, matrix, mode = FUR) => list.push({ mesh, m: matrix, mode });
	const baseScale = m.standing ? sizeScale(size) : (young ? [0.92, 0.86, 0.92] : sizeScale(size)).map((v, i) => v * (m.bScale?.[i] ?? 1));
	const root = place([0, pose.hop || 0, pose.lean * 0.08], [pose.lean * 0.05, 0, 0], baseScale);
	const chest = mul(root, place([0, 0, 0], [0, 0, 0], [1 + pose.breath, 1 + pose.breath * 0.6, 1 + pose.breath]));
	add(m.body, chest);
	add(m.bodyLocks, chest, LOCK);
	if (m.bodyNails) add(m.bodyNails, chest, GLOSS);
	if (m.bandage) add(m.bandage, chest, 6); // gauze
	if (scarf) {
		add(m.scarf, chest, KNIT);
		add(m.tag, chest, GLOSS);
	}
	const shoulder = m.shoulder || [0.25, 1.05, 0.2];
	const wave = pose.wave || 0;
	const paw = mul(root, mul(place(shoulder, [-pose.paw * (m.standing ? 1.02 : 1.05), pose.paw * 0.18 + wave * 0.16, pose.paw * 0.12 + wave * 0.12]), place(shoulder.map((v) => -v))));
	add(m.paw, paw);
	add(m.pawLocks, paw, LOCK);
	if (m.pawNails) add(m.pawNails, paw, GLOSS);
	const tail = mul(root, m.standing ? place(m.rump, [0, pose.wag * 0.6, 0]) : place(m.rump || [-0.3, 0.3, -0.58], [0, 0.25 + pose.wag, -0.12 - pose.wag * 0.35], [1.12, 1.12, 1.12]));
	add(m.tail, tail);
	add(m.tailLocks, tail, LOCK);
	for (const part of list.slice(-2)) part.curl = m.standing ? [(pose.lag || 0) * 0.6, 0, 0] : [0, 0, (pose.lag || 0) * -0.5];
	const headScale = (m.standing ? [1, 1, 1] : young ? [1.3, 1.34, 1.12] : size === 1 ? [1.12, 1.12, 1.08] : [1.04, 1.04, 1.04]).map((v) => v * (m.headK || 1));
	// A standing pet is seen from its side, so it turns its face towards the viewer.
	const head = mul(root, mul(place(m.head0 || HEAD, [0, 0, pose.headZ]), place([0, 0, 0], [pose.headX, pose.headY + (m.standing ? 0.38 : 0), 0], headScale)));
	add(m.head, head);
	add(m.headLocks, head, LOCK);
	if (m.cone) add(m.cone, head, PLAIN);
	const sn = m.snout || 1;
	if (pose.jaw > 0.12) add(m.mouth, mul(head, place([0, 0, (sn - 1) * 0.55])), PLAIN);
	add(m.jaw, mul(head, mul(place([0, -0.22, 0.2 * sn], [Math.min(0.7, pose.jaw) * 0.42, 0, 0]), place([0, -0.04, -0.02]))));
	if (pose.jaw > 0.12) add(m.tongue, mul(head, mul(place([0, -0.22, 0.2 * sn], [Math.min(0.7, pose.jaw) * 0.36, 0, 0]), place([0, -0.005, -0.04]))), GLOSS);
	add(m.smile, head, PLAIN);
	add(m.nose, mul(head, place([0, -0.075, m.noseZ || 0.925 * sn + Math.max(0, 1 - sn) * 0.12], [0.12, 0, 0], [1.3, 1.3, 1.2])), GLOSS);
	for (const s of [-1, 1]) {
		const k = 1.1 * (m.eyeK || 1);
		const socket = mul(head, place([s * 0.22, 0.052, 0.458 + (1 - (m.eyeK || 1)) * 0.1], [0, s * 0.2, 0], [k, k, k]));
		if (pose.lid > 0.6) {
			add(m.cover, socket);
			add(m.shut, socket, PLAIN);
		} else {
			add(m.eye, socket, GLOSS);
			add(m.glint, mul(socket, place([-0.03, 0.032, 0.088])), PLAIN);
			add(m.glintSm, mul(socket, place([0.026, -0.024, 0.089])), PLAIN);
			add(m.lid, mul(socket, place([0, 0, 0], [-0.98 + pose.lid * 1.9, 0, 0])), PLAIN);
		}
		const ear = mul(head, earAt(m, s, m.cone ? 0 : pose.ear)); // a cone holds them still
		add(s < 0 ? m.earL : m.earR, ear);
		add(s < 0 ? m.earLocksL : m.earLocksR, ear, LOCK);
	}
	const at = (matrix, p) => [0, 1, 2].map((r) => matrix[r] * p[0] + matrix[4 + r] * p[1] + matrix[8 + r] * p[2] + matrix[12 + r]);
	const touch = {
		nose: [at(head, [0, -0.07, 0.95]), 0.19], head: [at(head, [0, 0.3, 0.3]), 0.55],
		paw: [at(paw, m.standing ? [m.shoulder[0], 0.2, m.shoulder[2] + 0.1] : [0.31, 0.2, 0.75]), 0.28],
		other: [at(root, m.standing ? [-m.shoulder[0], 0.2, m.shoulder[2] + 0.1] : [-0.31, 0.2, 0.75]), 0.28],
	};
	return { list, touch, mouth: at(head, [0, -0.34, 0.94]) };
}

export { FLOOR, PLAIN };
