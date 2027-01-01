const len = Math.hypot;
export const ball = (c, r) => (x, y, z) => len(x - c[0], y - c[1], z - c[2]) - r;
export const egg = (c, r) => (x, y, z) => {
	const px = (x - c[0]) / r[0], py = (y - c[1]) / r[1], pz = (z - c[2]) / r[2];
	const k0 = len(px, py, pz), k1 = len(px / r[0], py / r[1], pz / r[2]);
	return k1 ? k0 * (k0 - 1) / k1 : -Math.min(...r);
};
export const limb = (a, b, r0, r1 = r0) => {
	const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
	return (x, y, z) => {
		const px = x - a[0], py = y - a[1], pz = z - a[2];
		const t = Math.max(0, Math.min(1, (px * d[0] + py * d[1] + pz * d[2]) / dd));
		return len(px - d[0] * t, py - d[1] * t, pz - d[2] * t) - (r0 + (r1 - r0) * t);
	};
};
const smin = (a, b, k) => {
	const h = Math.max(0, Math.min(1, 0.5 + 0.5 * (b - a) / k));
	return b + (a - b) * h - k * h * (1 - h);
};
export const melt = (k, ...shapes) => (x, y, z) => {
	let d = shapes[0](x, y, z);
	for (let i = 1; i < shapes.length; i++) d = smin(d, shapes[i](x, y, z), k);
	return d;
};
export const carve = (base, k, ...cuts) => (x, y, z) => {
	let d = base(x, y, z);
	for (const cut of cuts) d = -smin(-d, cut(x, y, z), k);
	return d;
};

const hex = (s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16) / 255);
export const colour = hex;
export const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * Math.max(0, Math.min(1, t)));
/** 1 inside a ball of radius r, fading to 0 over `soft`. */
export const near = (p, c, r, soft = 0.1) => Math.max(0, Math.min(1, (r + soft - len(p[0] - c[0], p[1] - c[1], p[2] - c[2])) / soft));

export function sculpt(field, lo, hi, cell, paint) {
	const n = lo.map((v, i) => Math.ceil((hi[i] - v) / cell) + 1);
	const [nx, ny, nz] = n;
	const val = new Float32Array(nx * ny * nz);
	const at = (i, j, k) => i + nx * (j + ny * k);
	// Blocks far from the surface are filled without sampling every point.
	const B = 4, reach = cell * B * 1.9;
	for (let K = 0; K < nz; K += B) for (let J = 0; J < ny; J += B) for (let I = 0; I < nx; I += B) {
		const mid = field(lo[0] + (I + 1.5) * cell, lo[1] + (J + 1.5) * cell, lo[2] + (K + 1.5) * cell);
		const far = Math.abs(mid) > reach;
		for (let k = K; k < Math.min(K + B, nz); k++) for (let j = J; j < Math.min(J + B, ny); j++) for (let i = I; i < Math.min(I + B, nx); i++) {
			val[at(i, j, k)] = far ? mid : field(lo[0] + i * cell, lo[1] + j * cell, lo[2] + k * cell);
		}
	}
	const index = new Int32Array(nx * ny * nz).fill(-1);
	const pos = [], nrm = [], col = [], extra = [], idx = [];
	const corner = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
	const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
	const v = new Array(8);
	for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
		let mask = 0;
		for (let c = 0; c < 8; c++) {
			v[c] = val[at(i + corner[c][0], j + corner[c][1], k + corner[c][2])];
			if (v[c] < 0) mask |= 1 << c;
		}
		if (mask === 0 || mask === 255) continue;
		let sx = 0, sy = 0, sz = 0, count = 0;
		for (const [a, b] of edges) {
			if ((v[a] < 0) === (v[b] < 0)) continue;
			const t = v[a] / (v[a] - v[b]);
			sx += corner[a][0] + (corner[b][0] - corner[a][0]) * t;
			sy += corner[a][1] + (corner[b][1] - corner[a][1]) * t;
			sz += corner[a][2] + (corner[b][2] - corner[a][2]) * t;
			count++;
		}
		const p = [lo[0] + (i + sx / count) * cell, lo[1] + (j + sy / count) * cell, lo[2] + (k + sz / count) * cell];
		const e = cell * 0.6;
		let g = [field(p[0] + e, p[1], p[2]) - field(p[0] - e, p[1], p[2]),
			field(p[0], p[1] + e, p[2]) - field(p[0], p[1] - e, p[2]),
			field(p[0], p[1], p[2] + e) - field(p[0], p[1], p[2] - e)];
		const gl = len(...g) || 1;
		g = g.map((c) => c / gl);
		let ao = 1;
		for (const d of [0.08, 0.2]) ao -= Math.max(0, d - field(p[0] + g[0] * d, p[1] + g[1] * d, p[2] + g[2] * d)) * 1.5;
		const look = paint(p, g);
		index[at(i, j, k)] = pos.length / 3;
		pos.push(...p);
		nrm.push(...g);
		col.push(...look.c);
		extra.push(look.fur || 0, Math.max(0.35, ao));
	}
	for (let axis = 0; axis < 3; axis++) {
		const step = [[1, 0, 0], [0, 1, 0], [0, 0, 1]][axis];
		const u = [[0, 1, 0], [0, 0, 1], [1, 0, 0]][axis], w = [[0, 0, 1], [1, 0, 0], [0, 1, 0]][axis];
		for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
			const a = val[at(i, j, k)] < 0, b = val[at(i + step[0], j + step[1], k + step[2])] < 0;
			if (a === b) continue;
			const q = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([s, t]) => index[at(i - u[0] * s - w[0] * t, j - u[1] * s - w[1] * t, k - u[2] * s - w[2] * t)]);
			if (q.includes(-1)) continue;
			if (a) idx.push(q[0], q[1], q[2], q[0], q[2], q[3]);
			else idx.push(q[0], q[2], q[1], q[0], q[3], q[2]);
		}
	}
	return { pos: new Float32Array(pos), nrm: new Float32Array(nrm), col: new Float32Array(col), extra: new Float32Array(extra), idx: new Uint32Array(idx) };
}

/** Where a point moves for shorter or longer legs, a longer back and a wider barrel. `hip` is the top of the legs. */
export const moved = ([x, y, z], { leg = 1, girth = 1, body = 1 }, hip) => [x * girth, y < hip ? y * leg : y - hip * (1 - leg), z * body];
export function shape(mesh, spec, hip) {
	const { leg = 1, girth = 1, body = 1 } = spec;
	if (leg === 1 && girth === 1 && body === 1) return mesh;
	const { pos, nrm } = mesh;
	for (let i = 0; i < pos.length; i += 3) {
		const n = [nrm[i] / girth, nrm[i + 1] / (pos[i + 1] < hip ? leg : 1), nrm[i + 2] / body], size = Math.hypot(...n) || 1;
		nrm.set(n.map((v) => v / size), i);
		pos.set(moved([pos[i], pos[i + 1], pos[i + 2]], spec, hip), i);
	}
	return mesh;
}

export const cuff = (f, mid, half) => (x, y, z) => Math.max(f(x, y, z), Math.abs(y - mid) - half);
export function wound(mesh) {
	const { pos, nrm } = mesh;
	for (let i = 0; i < pos.length; i += 3) {
		const q = (pos[i + 1] - pos[i] * 0.45 + pos[i + 2] * 0.25) / 0.07;
		for (let k = 0; k < 3; k++) pos[i + k] += nrm[i + k] * 0.009 * (q - Math.floor(q) - 0.5);
	}
	return mesh;
}

// A tail's control points as one even curve that still passes through each of them.
export const smooth = (p) => p.slice(1).flatMap((b, i) => [0, 0.25, 0.5, 0.75].map((t) => p[i].map((a, k) => {
	const m = (b[k] - (p[i - 1] || p[i])[k]) / 2, n = ((p[i + 2] || b)[k] - a) / 2;
	return a + t * (m + t * (3 * (b[k] - a) - 2 * m - n + t * (2 * (a - b[k]) + m + n)));
}))).concat([p.at(-1)]);

export function locks(base, density, style, tip) {
	const { pos, nrm, col, idx } = base;
	const P = [], N = [], C = [], E = [], I = [];
	let seed = 11, owed = 0;
	const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
	const SEG = 7;
	const get = (a, i) => [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]];
	for (let f = 0; f < idx.length; f += 3) {
		const v = [idx[f], idx[f + 1], idx[f + 2]], p = v.map((i) => get(pos, i));
		const u = p[1].map((c, i) => c - p[0][i]), w = p[2].map((c, i) => c - p[0][i]);
		owed += len(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) / 2 * density;
		for (; owed >= 1; owed--) {
			let a = rnd(), b = rnd();
			if (a + b > 1) { a = 1 - a; b = 1 - b; }
			const mixOf = (arr) => [0, 1, 2].map((i) => arr[v[0] * 3 + i] * (1 - a - b) + arr[v[1] * 3 + i] * a + arr[v[2] * 3 + i] * b);
			const at = mixOf(pos), n = unit(mixOf(nrm)), look = style(at, n);
			if (!look) continue;
			const length = look.len * (0.75 + rnd() * 0.5), width = look.width * (0.8 + rnd() * 0.4);
			const c = mixOf(col), shade = 0.9 + rnd() * 0.2, phase = at[0] * 9 + at[2] * 7 + rnd() * 1.2;
			const along = look.comb.map((g, i) => g - n[i] * (look.comb[0] * n[0] + look.comb[1] * n[1] + look.comb[2] * n[2]));
			const d = len(...along) > 0.1 ? unit(along) : unit(cross(n, [1, 0, 0]));
			const side = unit(cross(n, d));
			const first = P.length / 3;
			for (let k = 0; k <= SEG; k++) {
				const t = k / SEG;
				const sway = Math.sin(t * 6.6 + phase) * look.wave * Math.min(1, t * 2);
				const lift = 0.012 + length * (look.lift ?? 0.2) * Math.sin(t * Math.PI * 0.75);
				const centre = [0, 1, 2].map((i) => at[i] + d[i] * length * t + side[i] * sway + n[i] * lift);
				centre[1] -= length * 0.22 * t * t;
				const half = width * (1 - t * t * 0.9) * (0.6 + 0.4 * Math.min(1, t * 3));
				for (const s of [-1, 0, 1]) {
					P.push(...centre.map((q, i) => q + side[i] * half * s + n[i] * half * (s ? 0 : 0.7)));
					N.push(...unit(n.map((q, i) => q + side[i] * s * 0.75)));
					C.push(...mix(c.map((q) => q * shade), tip, t * t * (look.tip ?? 0.4)));
					E.push(s, t);
				}
			}
			for (let k = 0; k < SEG; k++) for (let s = 0; s < 2; s++) {
				const q = first + k * 3 + s;
				I.push(q, q + 1, q + 3, q + 1, q + 4, q + 3);
			}
		}
	}
	return { pos: new Float32Array(P), nrm: new Float32Array(N), col: new Float32Array(C), extra: new Float32Array(E), idx: new Uint32Array(I) };
}

export const mul = (a, b) => {
	const out = new Float32Array(16);
	for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
		for (let k = 0; k < 4; k++) out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
	}
	return out;
};
export function place([x, y, z] = [0, 0, 0], [rx, ry, rz] = [0, 0, 0], [sx, sy, sz] = [1, 1, 1]) {
	const [a, b, c, d, e, f] = [Math.cos(rx), Math.sin(rx), Math.cos(ry), Math.sin(ry), Math.cos(rz), Math.sin(rz)];
	return new Float32Array([
		(c * e + d * b * f) * sx, a * f * sx, (-d * e + c * b * f) * sx, 0,
		(-c * f + d * b * e) * sy, a * e * sy, (d * f + c * b * e) * sy, 0,
		d * a * sz, -b * sz, c * a * sz, 0,
		x, y, z, 1,
	]);
}
const unit = (v) => { const l = len(...v); return v.map((c) => c / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export function lookAt(eye, target) {
	const z = unit(eye.map((v, i) => v - target[i])), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
	const dot = (a) => -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
	return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, dot(x), dot(y), dot(z), 1]);
}
const perspective = (half, aspect) => {
	const f = 1 / Math.tan(half), n = 1, far = 60;
	return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + n) / (n - far), -1, 0, 0, 2 * far * n / (n - far), 0]);
};
const ortho = (r) => new Float32Array([1 / r, 0, 0, 0, 0, 1 / r, 0, 0, 0, 0, -1 / 12, 0, 0, 0, -1, 1]);

export const FUR = 0, GLOSS = 1, KNIT = 2, FLOOR = 3, PLAIN = 4, LOCK = 5;
const LIGHT = unit([-0.46, 0.78, 0.56]);
const VERT = `
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 c; layout(location=3) in vec2 e;
uniform mat4 model, view, light; uniform int layers; uniform mediump int mode;
uniform vec3 curl;
uniform vec4 wind; // the air's push, and the time
out vec3 vn, vp, vc, vo; out vec4 vl; out float h, ao, fur; out vec4 clip;
void main() {
	h = layers > 1 ? float(gl_InstanceID) / float(layers - 1) : 0.0;
	vec3 q = p + n * e.x * h;
	q += curl * dot(q, q); // a tail bends more towards its tip
	vec4 w = model * vec4(q, 1.0);
	w.y -= e.x * h * h * 0.75;
	// Air ripples the fur tips; skin, body and clothes stay where they are.
	float bend = mode == 0 ? e.x * h * h : mode == 5 ? 0.04 * e.x * e.x : 0.0;
	w.xyz += wind.xyz * bend * (1.0 + 0.7 * sin(dot(w.xyz, vec3(6.0, 4.0, 5.0)) - wind.w * 2.5));
	// Correct normals for the nonuniform head, limb and body scales.
	mat3 M = mat3(model);
	vn = M * (n / vec3(dot(M[0],M[0]),dot(M[1],M[1]),dot(M[2],M[2]))); vp = w.xyz; vo = p; vc = c; ao = e.y; fur = e.x;
	vl = light * w;
	gl_Position = view * w;
	clip = gl_Position;
}`;
const FRAG = `
in vec3 vn, vp, vc, vo; in vec4 vl; in float h, ao, fur; in vec4 clip;
uniform vec3 eye, sun, tint, shade; uniform float seed; uniform int mode; uniform highp sampler2DShadow shadow; out vec4 o;
float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
float lit() {
	vec3 q = vl.xyz / vl.w * 0.5 + 0.5;
	if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) return 1.0;
	float r = 1.25 / 1024.0, z = q.z - 0.0028;
	float s = texture(shadow, vec3(q.xy, z)) * 0.24;
	s += (texture(shadow, vec3(q.xy + vec2(r, 0.0), z)) + texture(shadow, vec3(q.xy - vec2(r, 0.0), z))
		+ texture(shadow, vec3(q.xy + vec2(0.0, r), z)) + texture(shadow, vec3(q.xy - vec2(0.0, r), z))) * 0.12;
	s += (texture(shadow, vec3(q.xy + vec2(r, r) * 0.8, z)) + texture(shadow, vec3(q.xy + vec2(-r, r) * 0.8, z))
		+ texture(shadow, vec3(q.xy + vec2(r, -r) * 0.8, z)) + texture(shadow, vec3(q.xy - vec2(r, r) * 0.8, z))) * 0.07;
	return s;
}
float star(vec2 p) {
	float r = length(p), a = atan(p.y, p.x);
	return step(r, 0.012 + 0.05 * pow(abs(cos(a * 4.0)), 14.0));
}
void main() {
	// Suppress unresolved hair detail on small previews and skip bare skin shells.
	float detail = 1.0 - smoothstep(0.009, 0.036, length(fwidth(vo)));
	if (mode == 0 && h > 0.0 && fur <= 0.0001) discard;
	float light01 = lit();
	if (mode == 3) {
		float r = length(vp.xz);
		float pool = (1.0 - smoothstep(0.2, 1.9, r)) * 0.22;
		float umbra = (1.0 - light01) * 0.36 * (1.0 - smoothstep(0.9, 2.2, r));
		vec2 screen = clip.xy / clip.w;
		float a = max(pool, umbra) * (1.0 - smoothstep(0.76, 1.0, abs(screen.x))) * smoothstep(-1.0, -0.82, screen.y);
		o = vec4(mix(tint, vec3(0.14, 0.10, 0.08), umbra / max(a, 0.001)) * a, a);
		return;
	}
	vec3 base = vc * shade;
	float root = 1.0;
	if (mode == 0 && h > 0.0) {
		// Crisp high-definition fur strands with clear depth contrast.
		vec3 q = vec3(vo.x * 78.0 + seed * 17.0 + sin(vo.y * 16.0 + vo.z * 5.0 + seed) * 2.6, vo.y * 10.5 + sin(vo.x * 24.0 + seed) * 0.5, vo.z * 78.0 + seed * 13.0 + cos(vo.y * 14.0 + seed) * 2.2);
		float r = hash(floor(q));
		float fine = hash(floor(q * vec3(1.85, 1.3, 1.85)));
		base *= 1.0 + detail * (fine - 0.5) * 0.16;
		if (r < h * 0.84) discard;
		base *= 1.0 + (r - 0.5) * mix(0.06, 0.22, detail);
		root = mix(0.74, 1.08, h);
	} else if (mode == 0) root = fur > 0.0 ? 0.78 : 1.0;
	float turn = fract((vo.y - vo.x * 0.45 + vo.z * 0.25) / 0.07);
	if (mode == 6) {
		base *= 0.78 + 0.22 * smoothstep(0.0, 0.4, turn) + 0.1 * smoothstep(0.85, 1.0, turn);
		base *= 1.0 + detail * 0.1 * sin((vo.x + vo.z) * 190.0) * sin(vo.y * 190.0);
	}
	float depth = ao;
	if (mode == 5) {
		float strand = sin(fur * 14.0 + sin(ao * 10.0) * 1.4);
		float fibre = sin(fur * 49.0 + 1.7 * sin(ao * 5.0));
		base *= 0.98 + detail * (0.09 * strand + 0.055 * fibre);
		root = mix(0.68, 1.08, smoothstep(0.0, 0.5, ao)) * (1.0 - 0.18 * fur * fur);
		depth = 1.0;
	}
	vec3 N = normalize(vn), V = normalize(eye - vp);
	if (mode == 6) N = normalize(N + vec3(0.0, 0.6 * turn - 0.3, 0.0));
	if (mode == 2) {
		float knit = sin(vo.x * 165.0 + sin(vo.y * 100.0) * 1.8) * sin(vo.y * 100.0);
		base *= 0.88 + 0.18 * knit;
		float s = star((vo.xy - vec2(0.0, 1.34)) * 0.68) + star(vo.xy - vec2(-0.29, 1.52)) + star(vo.xy - vec2(0.27, 1.5)) + star((vo.xy - vec2(-0.13, 1.17)) * 1.2) + star((vo.xy - vec2(0.14, 1.16)) * 1.2);
		float hemDist = abs((0.95 - vo.y) * 0.62 + abs(vo.x) * 0.62 + 0.032);
		float stitch = step(hemDist, 0.013) * step(0.18, sin(vo.x * 74.0)) * step(0.15, vo.z);
		base = mix(base, vec3(0.98, 0.93, 0.76), min(s + stitch * 0.9, 1.0) * step(0.18, vo.z));
	}
	// Balanced daylight key + crisp shadow definition without overexposure or haze.
	vec3 albedo = pow(base, vec3(2.2)) * root;
	float ndl = max(dot(N, sun), 0.0);
	float wrap = max((dot(N, sun) + 0.16) / 1.16, 0.0);
	float key = wrap * mix(0.42, 1.0, light01);
	vec3 hemi = mix(vec3(0.22, 0.19, 0.17), vec3(0.42, 0.46, 0.50), N.y * 0.5 + 0.5);
	vec3 c = albedo * mix(0.55, 1.0, depth) * (key * vec3(1.08, 1.02, 0.94) + hemi);
	// Subtle crisp rim separation with gentle backlight floor so dark/black coats stay legible against dark backdrops.
	float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
	vec3 rimBase = mix(vec3(0.10, 0.12, 0.14), albedo, 0.55);
	c += fresnel * vec3(0.46, 0.42, 0.36) * (mode == 1 ? 0.16 : 0.42) * rimBase;
	if (mode == 1) {
		vec3 R = reflect(-V, N);
		c += pow(max(dot(R, sun), 0.0), 96.0) * 1.85 + pow(max(dot(R, normalize(vec3(0.45, 0.35, 0.85))), 0.0), 36.0) * 0.22;
	}
	// Soft shoulder highlight roll-off + luminance-preserving vibrance boost for rich, clear color.
	c = c / (1.0 + c * 0.28);
	vec3 srgb = pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
	float lum = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
	srgb = clamp(mix(vec3(lum), srgb, 1.18), 0.0, 1.0);
	o = vec4(srgb, 1.0);
}`;

export function renderer(canvas) {
	const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true });
	if (!gl) return null;
	const shader = (type, src) => {
		const s = gl.createShader(type);
		gl.shaderSource(s, '#version 300 es\nprecision highp float;\n' + src);
		gl.compileShader(s);
		return s;
	};
	const program = (frag) => {
		const p = gl.createProgram();
		gl.attachShader(p, shader(gl.VERTEX_SHADER, VERT));
		gl.attachShader(p, shader(gl.FRAGMENT_SHADER, frag));
		gl.linkProgram(p);
		if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
		const names = ['model', 'view', 'light', 'layers', 'eye', 'sun', 'tint', 'shade', 'seed', 'mode', 'shadow', 'wind', 'curl'];
		return { p, u: Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(p, n)])) };
	};
	const main = program(FRAG);
	const depth = program('void main() {}');
	const SIZE = 1024;
	const map = gl.createTexture();
	gl.bindTexture(gl.TEXTURE_2D, map);
	gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SIZE, SIZE);
	for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
		[gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
	const fbo = gl.createFramebuffer();
	gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
	gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, map, 0);
	gl.bindFramebuffer(gl.FRAMEBUFFER, null);
	const uploaded = new Map();
	const upload = (mesh) => {
		let u = uploaded.get(mesh);
		if (u) return u;
		const vao = gl.createVertexArray(), buffers = [];
		const buffer = () => { const b = gl.createBuffer(); buffers.push(b); return b; };
		gl.bindVertexArray(vao);
		[[mesh.pos, 3], [mesh.nrm, 3], [mesh.col, 3], [mesh.extra, 2]].forEach(([data, size], slot) => {
			gl.bindBuffer(gl.ARRAY_BUFFER, buffer());
			gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
			gl.enableVertexAttribArray(slot);
			gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 0, 0);
		});
		gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer());
		gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.STATIC_DRAW);
		uploaded.set(mesh, u = { vao, buffers, count: mesh.idx.length });
		return u;
	};

	return {
		gl,
		free(meshes = [...uploaded.keys()]) {
			for (const mesh of meshes) {
				const u = uploaded.get(mesh);
				if (!u) continue;
				gl.deleteVertexArray(u.vao);
				u.buffers.forEach((b) => gl.deleteBuffer(b));
				uploaded.delete(mesh);
			}
		},
		name: () => { const info = gl.getExtension('WEBGL_debug_renderer_info'); return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : 'unknown'; },
		draw(items, camera, { layers, tint, wind = [0, 0, 0, 0], width = canvas.width, height = canvas.height }) {
			const lightView = mul(ortho(2.9), lookAt(LIGHT.map((v, i) => v * 6 + [0, 1.2, 0][i]), [0, 1.2, 0]));
			const view = mul(perspective(camera.half, width / height), lookAt(camera.eye, camera.target));
			gl.enable(gl.DEPTH_TEST);
			const pass = (prog, shadowPass) => {
				gl.useProgram(prog.p);
				gl.uniformMatrix4fv(prog.u.view, false, shadowPass ? lightView : view);
				gl.uniformMatrix4fv(prog.u.light, false, lightView);
				gl.uniform3fv(prog.u.eye, camera.eye);
				gl.uniform3fv(prog.u.sun, LIGHT);
				gl.uniform3fv(prog.u.tint, tint);
				gl.uniform4fv(prog.u.wind, wind);
				for (const item of items) {
					if (!item?.mesh?.pos || (shadowPass && item.mode === FLOOR)) continue;
					const u = upload(item.mesh);
					const n = item.mode === FUR && !shadowPass ? layers : 1;
					gl.uniform1i(prog.u.layers, n);
					gl.uniform1i(prog.u.mode, item.mode);
					if (prog.u.shade) gl.uniform3fv(prog.u.shade, item.shade || [1, 1, 1]);
					if (prog.u.seed) gl.uniform1f(prog.u.seed, item.seed || 0);
					gl.uniformMatrix4fv(prog.u.model, false, item.m);
					if (prog.u.curl) gl.uniform3fv(prog.u.curl, item.curl || [0, 0, 0]);
					gl.bindVertexArray(u.vao);
					gl.drawElementsInstanced(gl.TRIANGLES, u.count, gl.UNSIGNED_INT, 0, n);
				}
			};
			gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
			gl.bindTexture(gl.TEXTURE_2D, null);
			gl.viewport(0, 0, SIZE, SIZE);
			gl.clear(gl.DEPTH_BUFFER_BIT);
			gl.disable(gl.BLEND);
			pass(depth, true);
			gl.bindFramebuffer(gl.FRAMEBUFFER, null);
			gl.bindTexture(gl.TEXTURE_2D, map);
			gl.viewport(0, 0, width, height);
			gl.clearColor(0, 0, 0, 0);
			gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
			gl.enable(gl.BLEND);
			gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
			pass(main, false);
		},
	};
}
