// The standing body of a grown dog or cat, built from joints so that leg length, back length,
// chest depth, waist, neck, paws, toes and tail all show. Puppies, kittens and groups keep the seated body.
import { ball, carve, colour, egg, limb, melt, mix, near, sculpt } from './sculpt.js?v=9';

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ramp = (v, a, b) => Math.max(0, Math.min(1, (v - a) / (b - a)));

/** How much the form's size at maturity scales a pet. */
export const sizeScale = (size) => ({ 1: [0.87, 0.85, 0.87], 3: [1.06, 1.07, 1.05], 4: [1.11, 1.12, 1.09] }[size] || [1, 1, 1]);

/** Toe offsets (4 standard weight-bearing toes, or 5 with medial thumb for polydactyl front paws). */
export function toeLayout(paw) {
	const { x, y, z, rx, ry, rz, s = 1, poly = false } = paw;
	const base = [[-0.64, 0.74], [-0.22, 0.96], [0.22, 0.96], [0.64, 0.74]]
		.map(([u, f]) => [x + u * rx, y, z + f * rz, u]);
	if (poly) base.push([x - s * rx * 1.02, y + ry * 0.08, z + rz * 0.48, -s * 1.02]);
	return base;
}

/** 0..1 underside pad mask (dogs: 4 oval digital pads + heart central pad; cats: 4-5 round toe beans + 3-lobed pad). */
export function pawPad(p, paws, isCat) {
	let best = 0;
	for (const paw of paws) {
		const { x, y, z, rx, ry, rz, s = 1, poly = false } = paw;
		const under = ramp(y - ry * 0.48 - p[1], 0, ry * 0.24);
		if (under <= 0 || Math.abs(p[0] - x) > rx * 1.45 || Math.abs(p[2] - z) > rz * 1.35) continue;
		const py = y - ry * 0.88;
		// Central metacarpal/metatarsal pad: heart/triangular for dogs, 3-lobed cushion for cats.
		const cr = rx * (isCat ? 0.34 : 0.38);
		let pad = Math.max(
			near(p, [x, py, z + rz * 0.04], cr, cr * 0.42),
			near(p, [x - rx * 0.22, py, z - rz * 0.16], cr * 0.82, cr * 0.38),
			near(p, [x + rx * 0.22, py, z - rz * 0.16], cr * 0.82, cr * 0.38),
		);
		// 4 arched digital pads / toe beans (plus medial thumb bean on polydactyl front paws).
		const dr = rx * (isCat ? 0.20 : 0.21);
		for (const [tx, , tz, u] of toeLayout(paw)) {
			const pz = z + (tz - z) * (Math.abs(u) > 0.9 ? 0.72 : 0.58);
			pad = Math.max(pad, near(p, [tx * 0.92 + x * 0.08, py + ry * 0.08, pz], dr, dr * 0.45));
		}
		if (poly) pad = Math.max(pad, near(p, [x - s * rx * 0.9, py + ry * 0.1, z + rz * 0.34], dr * 0.92, dr * 0.42));
		pad *= under;
		if (pad > best) best = pad;
	}
	return best;
}

/** Parametric curved 3D claws/nails mesh (blunt non-retractable dog nails vs delicate sheathed cat claw tips). */
export function buildClaws(paws, { isCat = false, hex = '#261e1c', short = false, map = null } = {}) {
	const P = [], N = [], C = [], E = [], I = [];
	const baseCol = colour(hex), tipCol = mix(baseCol, colour(isCat ? '#f7f1e6' : '#8a7a6a'), isCat ? 0.45 : 0.28);
	const SIDES = 6, RINGS = 4;
	const addClaw = (origin, dir, len, r0, r1, drop) => {
		const dl = Math.hypot(...dir) || 1;
		const f = dir.map((v) => v / dl);
		const side = [f[2], 0, -f[0]];
		const sl = Math.hypot(...side) || 1;
		const sx = side.map((v) => v / sl);
		const up = [f[1] * sx[2] - f[2] * sx[1], f[2] * sx[0] - f[0] * sx[2], f[0] * sx[1] - f[1] * sx[0]];
		const first = P.length / 3;
		for (let r = 0; r <= RINGS; r++) {
			const t = r / RINGS;
			const rad = r0 + (r1 - r0) * (t ** 1.15);
			const cx = origin[0] + f[0] * len * t;
			const cy = origin[1] + f[1] * len * t - drop * t * t;
			const cz = origin[2] + f[2] * len * t;
			const col = mix(baseCol, tipCol, t);
			for (let j = 0; j < SIDES; j++) {
				const a = (j / SIDES) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
				const nx = sx[0] * ca + up[0] * sa, ny = sx[1] * ca + up[1] * sa, nz = sx[2] * ca + up[2] * sa;
				const pt = [cx + nx * rad, cy + ny * rad, cz + nz * rad];
				const mp = map ? map(pt) : pt;
				P.push(...mp);
				N.push(nx, ny, nz);
				C.push(...col);
				E.push(0, 1);
			}
		}
		const tipPt = [origin[0] + f[0] * (len + r1 * 0.7), origin[1] + f[1] * len - drop - r1 * 0.4, origin[2] + f[2] * (len + r1 * 0.7)];
		const tipIdx = P.length / 3;
		P.push(...(map ? map(tipPt) : tipPt));
		N.push(...f);
		C.push(...tipCol);
		E.push(0, 1);
		for (let r = 0; r < RINGS; r++) for (let j = 0; j < SIDES; j++) {
			const nj = (j + 1) % SIDES, a = first + r * SIDES + j, b = first + r * SIDES + nj;
			const c = a + SIDES, d = b + SIDES;
			I.push(a, c, b, b, c, d);
		}
		const last = first + RINGS * SIDES;
		for (let j = 0; j < SIDES; j++) I.push(last + j, tipIdx, last + (j + 1) % SIDES);
	};
	for (const paw of paws) {
		const { x, y, z, rx, ry, rz, s = 1, front = false } = paw;
		const k = rx / (isCat ? 0.115 : 0.13);
		const len = (isCat ? 0.02 : short ? 0.036 : 0.052) * k;
		const r0 = (isCat ? 0.0085 : short ? 0.015 : 0.0185) * k;
		const r1 = (isCat ? 0.0025 : 0.0085) * k;
		const drop = (isCat ? 0.009 : short ? 0.014 : 0.022) * k;
		for (const [tx, , tz, u] of toeLayout(paw)) {
			const splay = u * 0.22;
			const oz = z + (tz - z) * (isCat ? 0.97 : 0.9);
			const oy = y - ry * (isCat ? 0.26 : 0.18);
			addClaw([tx, oy, oz], [splay, isCat ? -0.18 : -0.1, 1], len, r0, r1, drop);
		}
		// Subtle medial front dewclaw on dogs (higher on inner pastern).
		if (!isCat && front && !short) {
			addClaw([x - s * rx * 0.74, y + ry * 1.15, z - rz * 0.36], [-s * 0.5, -0.35, 0.72], 0.03 * k, 0.013 * k, 0.0055 * k, 0.011 * k);
		}
	}
	return { pos: new Float32Array(P), nrm: new Float32Array(N), col: new Float32Array(C), extra: new Float32Array(E), idx: new Uint32Array(I) };
}

/** Body measurements from a breed's researched proportions (1 is a Labrador or a house cat). */
export function standDims(b, cat) {
	const girth = clamp(b.girth, 0.75, 1.3), leg = clamp(b.leg, 0.36, 1.4);
	if (cat) {
		return {
			legH: 0.78 * leg ** 1.4, depth: 0.58 * girth ** 0.7, wide: 0.25 * girth, long: 1.08 * clamp(b.body, 0.85, 1.25),
			tuck: clamp(1.3 - girth, 0.1, 0.6), neck: 0.3 * clamp(b.neck, 0.7, 1.4), bone: 0.82 * girth ** 0.9, bowed: 0,
		};
	}
	const legH = 0.92 * leg ** 1.3, small = b.size === 1, giant = b.size === 4;
	return {
		legH, depth: 0.8 * clamp(b.chest, 0.84, 1.26) * girth ** 0.5, wide: 0.33 * girth * clamp(b.chest, 0.92, 1.14),
		long: 1.34 * clamp(b.body, 0.84, 1.36), tuck: clamp(b.tuck, 0, 1), neck: 0.55 * clamp(b.neck, 0.65, 1.45),
		bone: 1.18 * girth ** 0.9 * (giant ? 1.16 : small ? 0.88 : 1) * (legH < 0.6 ? 1.12 : 1), bowed: girth > 1.08 && b.muzzle < 0.6 ? 0.08 : 0,
	};
}

/** Joints and shapes. The near front leg is separate, so it can be lifted to shake. */
export function standBody(d, { cat = false, polydactyl = false } = {}) {
	const { legH, depth: D, wide: W, long: L, tuck, neck, bone: k, bowed, arch = 0, slope = 0 } = d;
	const croup = slope * D * 0.24;
	const neckEnd = [0, legH + D * 0.82 + neck * 0.85, L * 0.32 + 0.08 + neck * 0.52];
	// Paired shoulder blades and haunches blend into the rib cage and pelvis.
	const shoulders = [-1, 1].map(s => limb(
		[s * W * 0.49, legH + D * 0.82, L * 0.13],
		[s * W * 0.65, legH + D * 0.43, L * 0.27],
		W * 0.28, W * (cat ? 0.39 : 0.44)));
	const haunches = [-1, 1].map(s => egg(
		[s * W * 0.54, legH + D * 0.44 - croup, -L * 0.33],
		[W * 0.5, D * 0.42, D * 0.36]));
	const torso = melt(0.14,
		...shoulders, ...haunches,
		egg([0, legH + D * 0.5, L * 0.22], [W * 1.02, D * 0.54, D * 0.6]),
		limb([0, legH + D * 0.64, L * 0.14], [0, legH + D * (0.64 + arch * 0.2), -L * 0.12], D * 0.36, D * (0.35 - tuck * 0.06)),
		limb([0, legH + D * (0.64 + arch * 0.2), -L * 0.12], [0, legH + D * 0.62 - croup, -L * 0.34], D * (0.35 - tuck * 0.06), D * (0.34 - tuck * 0.1)),
		egg([0, legH + D * (0.44 + tuck * 0.12), -L * 0.06], [W * 0.92, D * (0.42 - tuck * 0.2), L * 0.3]),
		egg([0, legH + D * 0.6 - croup, -L * 0.34], [W * 0.94, D * 0.42, D * 0.45]));
	const pawDesc = (x, z, s, front) => {
		const poly = cat && polydactyl && front;
		const rx = (cat ? 0.115 : 0.13) * k * (poly ? 1.2 : 1);
		const ry = cat ? 0.076 : 0.084;
		const rz = (cat ? 0.145 : 0.165) * k * (front ? 1 : 0.94);
		return { x, y: ry * 0.92, z, rx, ry, rz, s, front, poly };
	};
	const sculptedPaw = (pd) => {
		const { x, y, z, rx, ry, rz, s, poly } = pd;
		const parts = [
			egg([x, y, z], [rx, ry, rz]),
			egg([x, y + ry * 0.15, z + rz * 0.25], [rx * 0.92, ry * 0.85, rz * 0.72]),
		];
		for (const u of [-0.66, -0.22, 0.22, 0.66]) {
			const middle = Math.abs(u) < 0.4;
			parts.push(egg([x + u * rx, y * 0.88, z + rz * (middle ? 0.74 : 0.55)],
				[rx * 0.29, ry * (middle ? 0.78 : 0.69), rz * (cat ? 0.36 : 0.42)]));
		}
		if (poly) parts.push(egg([x - s * rx * 0.92, y + ry * 0.05, z + rz * 0.36], [rx * 0.42, ry * 0.76, rz * 0.54]));
		const cuts = [-0.44, 0, 0.44].map((u) => limb(
			[x + u * rx, y + ry * 1.15, z + rz * 0.58],
			[x + u * rx, y - ry * 0.35, z + rz * 1.18],
			(cat ? 0.014 : 0.017) * k,
		));
		if (poly) cuts.push(limb([x - s * rx * 0.76, y + ry * 1.0, z + rz * 0.35], [x - s * rx * 0.96, y - ry * 0.3, z + rz * 0.82], 0.014 * k));
		return carve(melt(0.03, ...parts), 0.012, ...cuts);
	};
	const frontPawL = pawDesc(-(W * 0.72 + 0.03), L * 0.29 + 0.11, -1, true);
	const frontPawR = pawDesc(W * 0.72 + 0.03, L * 0.29 + 0.11, 1, true);
	const hindPawL = pawDesc(-(W * 0.76 + 0.02), -L * 0.42, -1, false);
	const hindPawR = pawDesc(W * 0.76 + 0.02, -L * 0.42, 1, false);
	const front = (s, pd) => {
		const x = s * (W * 0.72 + 0.03), z = L * 0.29, wrist = 0.1 + legH * 0.18;
		const elbow = [x + s * bowed * 0.9, legH * 0.86 + D * 0.05, z - 0.068];
		const midFore = [x + s * bowed * 0.35, legH * 0.52, z - 0.01];
		const legParts = [
			limb([x * 0.84, legH + D * 0.44, z + 0.01], elbow, 0.165 * k, 0.122 * k),
			limb(elbow, midFore, 0.118 * k, 0.095 * k),
			limb(midFore, [x, wrist, z + 0.025], 0.095 * k, 0.078 * k),
			limb([x, wrist, z + 0.025], [x, 0.1, z + 0.068], 0.078 * k, 0.074 * k),
		];
		if (!cat) legParts.push(ball([x - s * 0.062 * k, 0.155, z + 0.03], 0.028 * k)); // subtle medial front dewclaw nub
		return melt(0.08, ...legParts, sculptedPaw(pd));
	};
	const hind = (s, pd) => {
		const x = s * (W * 0.74 + 0.02);
		const hip = [x * 0.82, legH + D * 0.52 - croup, -L * 0.33];
		const thigh = [x * 0.96, Math.max(0.32, legH * 0.84 + D * 0.16 - croup * 0.5), -L * 0.30];
		const stifle = [x * 1.0, Math.max(0.27, legH * 0.65 + D * 0.05), -L * 0.31];
		const calf = [x * 0.99, Math.max(0.21, legH * 0.46 + 0.04), -L * 0.37];
		const hock = [x, Math.max(0.16, legH * 0.29 + 0.04), -L * 0.40];
		return melt(0.105,
			egg([x * 0.86, legH + D * 0.44 - croup * 0.6, -L * 0.34], [0.22 * k, D * 0.35, D * 0.33]),
			limb(hip, thigh, 0.215 * k, 0.17 * k),
			limb(thigh, stifle, 0.165 * k, 0.132 * k),
			limb(stifle, calf, 0.128 * k, 0.098 * k),
			limb(calf, hock, 0.095 * k, 0.078 * k),
			limb(hock, [x, 0.1, -L * 0.38], 0.075 * k, 0.072 * k),
			sculptedPaw(pd));
	};
	const body = melt(0.095, melt(0.15, torso, limb([0, legH + D * 0.68, L * 0.28], neckEnd, D * 0.32, D * 0.22)),
		front(-1, frontPawL), hind(-1, hindPawL), hind(1, hindPawR));
	const legX = W * 0.72 + 0.03;
	// Clear +0.026 outside limb+fur shell so dark coat never z-fights through the white dressing.
	const wrapR0 = (cat ? 0.132 : 0.152) * k, wrapR1 = (cat ? 0.114 : 0.134) * k;
	return {
		body, paw: front(1, frontPawR), neckEnd,
		bodyPaws: [frontPawL, hindPawL, hindPawR], frontPaw: [frontPawR],
		shoulder: [W * 0.6, legH + D * 0.42, L * 0.29], rump: [0, legH + D * 0.78 - croup * 1.2, -L * 0.34 - D * 0.36],
		bounds: [[-W - 0.34, -0.06, -L * 0.62 - 0.35], [W + 0.34, neckEnd[1] + 0.3, neckEnd[2] + 0.3]],
		pawBounds: [[0, -0.06, L * 0.29 - 0.3], [W + 0.48, legH + D * 0.75, L * 0.29 + 0.44]],
		wrap: (serious = false) => limb([-legX, legH * (serious ? 0.72 : 0.56), L * 0.29], [-legX, legH * (serious ? 0.18 : 0.26), L * 0.31], wrapR0, wrapR1),
		wrapBounds: [[-W - 0.38, 0, L * 0.29 - 0.34], [-W * 0.15, legH * 0.92, L * 0.29 + 0.38]],
		wrapZ: L * 0.3,
		legX,
	};
}

/** Parametric veterinary recovery E-collar (cone) for Serious Injury (Health === 3). */
export function buildCone(head, locks, standing, rInner, rOuter, ears) {
	// Shaped round this head's own fur, so neither skull nor hair passes through it.
	const tilt = standing ? 0.45 : 0.1, up = Math.cos(tilt), fwd = Math.sin(tilt), pts = [];
	// Ears come with where they sit on the head, and are always enclosed.
	for (const [mesh, t] of [[head], [locks], ...ears]) for (let i = 0, p = mesh.pos; i < p.length; i += 3) {
		let [x, y, z] = p.subarray(i, i + 3);
		if (t) [x, y, z] = [0, 1, 2].map((k) => t[k] * x + t[4 + k] * y + t[8 + k] * z + t[12 + k]);
		y += 0.1;
		pts.push([y * fwd + z * up, Math.hypot(x, y * up - z * fwd), t ? 9 : rOuter + 0.15]);
	}
	const back = pts.reduce((m, q) => Math.min(m, q[2] < 9 ? q[0] : q[0] - 0.1), 0) + 0.06, step = (0.14 - back) / 10, radii = [rInner];
	for (let r = 1; r <= 10; r++) {
		let rad = rInner + (rOuter - rInner) * Math.sqrt(r / 10);
		for (const [u, far, cap] of pts) if (Math.abs(u - back - step * r) < step && far < cap) rad = Math.max(rad, far + 0.04);
		radii.push(Math.max(rad, radii[r - 1]));
	}
	const P = [], N = [], C = [], E = [], I = [], SEGS = 28;
	const innerCol = colour('#dfeef2'), rimCol = colour('#8b8f99'), bandCol = colour('#d94d3a');
	const rings = radii.map((rad, r) => [back + step * r, rad, r === 10 ? rimCol : mix(innerCol, colour('#f4fafb'), r / 20)]);
	rings.splice(0, 1, [back, rInner, bandCol], [back, rInner + 0.035, innerCol], [back, radii[1], innerCol]); // a narrow red neck band
	for (const side of [1, -1]) {
		const offset = P.length / 3;
		for (const [u, far, col] of rings) {
			const rad = far + (side < 0 ? -0.012 : 0), v = u + (side < 0 ? 0.01 : 0); // apart, or a flat part flickers
			for (let j = 0; j < SEGS; j++) {
				const a = (j / SEGS) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
				P.push(ca * rad, sa * rad * up + v * fwd - 0.1, v * up - sa * rad * fwd);
				N.push(ca * side * 0.85, sa * side * 0.85, -0.45 * side);
				C.push(...col);
				E.push(0, 0.92);
			}
		}
		for (let r = 0; r < rings.length - 1; r++) for (let j = 0; j < SEGS; j++) {
			const nj = (j + 1) % SEGS, a = offset + r * SEGS + j, b = offset + r * SEGS + nj;
			const c = a + SEGS, d = b + SEGS;
			if (side > 0) I.push(a, c, b, b, c, d);
			else I.push(a, b, c, b, d, c);
		}
	}
	return { pos: new Float32Array(P), nrm: new Float32Array(N), col: new Float32Array(C), extra: new Float32Array(E), idx: new Uint32Array(I) };
}

/** Where on a standing pet a point is: each value runs from 0 to 1. */
export function zones(p, d) {
	const { legH, depth: D, long: L } = d;
	return {
		low: ramp(legH * 0.55 - p[1], 0, 0.12),
		belly: ramp(legH + D * 0.26 - p[1], 0, 0.14),
		chest: ramp(p[2] - L * 0.32, 0, 0.24) * ramp(legH + D * 1.05 - p[1], 0, 0.22) * ramp(p[1] - legH * 0.72, 0, legH * 0.28),
		back: ramp(p[1] - (legH + D * 0.56), 0, 0.2) * ramp(L * 0.3 - p[2], 0, 0.22),
	};
}

export const sculptStanding = (field, bounds, paint, cell = 0.028) => sculpt(field, bounds[0], bounds[1], cell, paint);

/** Points that outline the standing pet, for fitting it in the picture. */
export function outline(meshes) {
	const points = [];
	const take = (mesh, at, scale = 1) => {
		if (mesh) for (let i = 0; i < mesh.pos.length; i += 36) points.push([0, 1, 2].map((k) => at[k] + mesh.pos[i + k] * scale));
	};
	const { head0, headK, rump, earTop } = meshes;
	take(meshes.body, [0, 0, 0]);
	take(meshes.paw, [0, 0, 0]);
	if (meshes.hasTail !== false) take(meshes.tail, rump);
	take(meshes.head, head0, headK);
	take(meshes.cone, head0, headK);
	for (const s of [-1, 1]) points.push([head0[0] + s * 0.45 * headK, head0[1] + earTop * headK, head0[2]]);
	return points;
}

/** Camera target and half-height for a standing pet. Small pets stay a little smaller than large ones. */
export function fitStanding(points, yaw, distance, pitch = 0.14) {
	const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
	// Each point as the camera sees it: across, up, and towards the camera.
	const seen = points.map(([x, y, z]) => {
		const near = x * sy + z * cy;
		return [x * cy - z * sy, y * cp - near * sp, near * cp + y * sp];
	});
	const middle = (i) => { const all = seen.map((q) => q[i]); return (Math.min(...all) + Math.max(...all)) / 2; };
	const u = middle(0), v = middle(1);
	// The picture's arch hides the top corners, so leave room around the pet.
	const needed = Math.max(...seen.map(([a, b, w]) => Math.max(Math.abs(a - u), Math.abs(b - v)) / (distance - w))) * 1.18;
	const half = needed + Math.max(0, 0.19 - needed) * 0.45;
	return { target: [u * cy, v / cp, -u * sy], half };
}
