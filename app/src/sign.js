/**
 * Signed campaign links. A signature shows that a link was not altered after its signer made it.
 * It does not show who the signer is: anyone can edit a campaign and sign it with their own key.
 * So donors compare the campaign code with the one the rescuer publishes in their own listing.
 */
const ALGORITHM = { name: 'ECDSA', namedCurve: 'P-256' };
const SIGNING = { name: 'ECDSA', hash: 'SHA-256' };
const ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'; // no I, L, O or U, which are easy to misread

const toBase64Url = (bytes) => btoa(String.fromCharCode(...new Uint8Array(bytes))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const fromBase64Url = (text) => Uint8Array.from(atob(String(text).replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));

/** The same data always gives the same text, whatever order its keys were written in. */
export function canonical(value) {
	if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
	if (value && typeof value === 'object') {
		return `{${Object.keys(value).filter((k) => value[k] !== undefined).sort().map((k) => `${JSON.stringify(k)}:${canonical(value[k])}`).join(',')}}`;
	}
	return JSON.stringify(value);
}

export const createKeys = () => crypto.subtle.generateKey(ALGORITHM, false, ['sign', 'verify']);

export async function campaignCode(publicKeyText) {
	const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', fromBase64Url(publicKeyText)));
	let bits = 0n;
	for (const b of hash.slice(0, 8)) bits = (bits << 8n) | BigInt(b);
	let code = '';
	for (let shift = 59n; shift >= 4n; shift -= 5n) code += ALPHABET[Number((bits >> shift) & 31n)];
	return code.replace(/(.{4})(?=.)/g, '$1-');
}

export async function signCampaign(campaign, keys) {
	const key = toBase64Url(await crypto.subtle.exportKey('raw', keys.publicKey));
	const signature = await crypto.subtle.sign(SIGNING, keys.privateKey, new TextEncoder().encode(canonical(campaign)));
	return { ...campaign, key, signature: toBase64Url(signature) };
}

/** status: 'unsigned', 'unchecked' (this browser cannot tell), 'changed' (the signature does not match) or 'intact' (unaltered since signing). */
export async function checkCampaign(signed) {
	const { key, signature, ...campaign } = signed ?? {};
	if (!key && !signature) return { status: 'unsigned', code: null };
	// Browsers withhold crypto.subtle on plain http: that is not a sign of tampering.
	if (!globalThis.crypto?.subtle) return { status: 'unchecked', code: null };
	try {
		const publicKey = await crypto.subtle.importKey('raw', fromBase64Url(key), ALGORITHM, false, ['verify']);
		const ok = await crypto.subtle.verify(SIGNING, publicKey, fromBase64Url(signature), new TextEncoder().encode(canonical(campaign)));
		return ok ? { status: 'intact', code: await campaignCode(key) } : { status: 'changed', code: null };
	} catch {
		return { status: 'changed', code: null };
	}
}
