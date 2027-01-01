/* Things made on this device for sharing or trying out. Nothing here is sent anywhere. */
import { createKeys, signCampaign } from './sign.js';

/* One key pair per browser, kept so a rescuer's campaign code stays the same. */
function stored(mode, run) {
	return new Promise((resolve, reject) => {
		const open = indexedDB.open('fur-raiser', 1);
		open.onupgradeneeded = () => open.result.createObjectStore('keys');
		open.onerror = () => reject(open.error);
		open.onsuccess = () => {
			const tx = open.result.transaction('keys', mode);
			const request = run(tx.objectStore('keys'));
			tx.oncomplete = () => { open.result.close(); resolve(request.result); };
			tx.onerror = () => reject(tx.error);
		};
	});
}

let keys;
const deviceKeys = () => keys ??= (async () => {
	try {
		const saved = await stored('readonly', (s) => s.get('link'));
		if (saved) return saved;
		const made = await createKeys();
		await stored('readwrite', (s) => s.put(made, 'link'));
		return made;
	} catch { return createKeys(); } // storage switched off: the code then lasts until the page closes
})();

/** The campaign with a signature, or unchanged where the browser cannot sign. */
export async function signed(campaign) {
	if (!globalThis.crypto?.subtle) return campaign;
	return signCampaign(campaign, await deviceKeys());
}

/** One CSV cell. A leading = + - @ would run as a formula in a spreadsheet. */
const cell = (value) => {
	const text = String(value);
	return `"${(/^[=+\-@\t\r]/.test(text) ? `'${text}` : text).replace(/"/g, '""')}"`;
};
export const toCsv = (rows) => rows.map((row) => row.map(cell).join(',')).join('\r\n');

export function download(name, blob) {
	const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
	link.click();
	setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

export async function careCard({ name, wait, lines, goal, code, picture }) {
	const canvas = Object.assign(document.createElement('canvas'), { width: 1080, height: 1350 });
	const g = canvas.getContext('2d');
	await document.fonts.ready;
	const write = (text, y, size, colour, face = 'Figtree') => {
		g.fillStyle = colour;
		let px = size;
		do { g.font = `700 ${px}px ${face}, sans-serif`; px -= 2; } while (g.measureText(text).width > 920 && px > 20);
		g.fillText(text, 80, y);
	};
	g.fillStyle = '#eef5e7';
	g.fillRect(0, 0, 1080, 1350);
	const bg = g.createRadialGradient(540, 290, 40, 540, 390, 520);
	bg.addColorStop(0, '#fff8eb');
	bg.addColorStop(1, '#f5d8b8');
	g.fillStyle = bg;
	g.beginPath();
	g.roundRect(80, 80, 920, 620, 48);
	g.fill();
	const pw = picture?.naturalWidth || picture?.width || 0;
	const ph = picture?.naturalHeight || picture?.height || 0;
	if (pw > 16 && ph > 16) {
		const scale = Math.min(920 / pw, 620 / ph);
		const w = pw * scale, h = ph * scale;
		g.save();
		g.clip();
		g.drawImage(picture, 540 - w / 2, 700 - h, w, h);
		g.restore();
	} else write('A care plan', 410, 64, '#16372e', 'Fraunces');
	write(name, 810, 96, '#16372e', 'Fraunces');
	write(wait, 870, 36, '#9a4119');
	lines.slice(0, 6).forEach((line, i) => write(line, 945 + i * 50, 34, '#3d564e'));
	write(`Estimated goal ${goal}`, 1255, 48, '#16372e', 'Fraunces');
	write(`A demo, not verified. No real payments.${code ? ` Campaign code ${code}` : ''}`, 1305, 28, '#3d564e');
	return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

/** Test pictures for the photo check, so nobody needs a file to hand. */
export async function samplePhoto(kind) {
	const canvas = Object.assign(document.createElement('canvas'), { width: 800, height: 800 });
	const g = canvas.getContext('2d');
	if (kind === 'other') {
		g.fillStyle = '#fff';
		g.fillRect(0, 0, 800, 800);
		g.fillStyle = '#222';
		g.font = '700 46px sans-serif';
		g.fillText('INVOICE 0042', 70, 100);
		g.font = '28px sans-serif';
		for (let i = 0; i < 16; i++) g.fillText(`Item ${i + 1} ................................ RM ${(i + 1) * 7}.00`, 70, 170 + i * 36);
	} else {
		const picture = new Image();
		picture.src = './assets/sample-dog.webp';
		await picture.decode();
		canvas.height = Math.round(800 * picture.naturalHeight / picture.naturalWidth);
		g.drawImage(picture, 0, 0, 800, canvas.height);
		if (kind === 'text') {
			g.fillStyle = '#fff';
			g.fillRect(0, 1040, 800, 120);
			g.fillStyle = '#c4161c';
			g.font = '900 72px sans-serif';
			g.fillText('PLEASE ADOPT ME!', 60, 1126, 680);
		}
	}
	const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
	return new File([blob], `sample-${kind}.jpg`, { type: 'image/jpeg' });
}
