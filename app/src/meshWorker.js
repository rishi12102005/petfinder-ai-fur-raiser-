import { buildDog, props } from './dog.js?v=9';
import { buildCat } from './cat.js?v=9';

const build = async ({ id, look, thin }) => {
	const meshes = look.props ? props() : await (look.cat ? buildCat : buildDog)(look, thin);
	// Transfer only TypedArray buffers; metadata flags stay cloned cleanly.
	const buffers = [...new Set(Object.values(meshes).flatMap((mesh) => (mesh && typeof mesh === 'object'
		? Object.values(mesh).map((a) => a?.buffer).filter((b) => b instanceof ArrayBuffer)
		: [])))];
	postMessage({ id, meshes }, buffers);
};

// One pet at a time: props first, then the newest, so a changed pet does not wait behind the ones it replaced.
const jobs = [];
let busy;
onmessage = async ({ data }) => {
	jobs.push(data);
	if (busy) return;
	busy = true;
	while (jobs.length) {
		const i = jobs.findIndex((job) => job.look.props);
		await build(jobs.splice(i < 0 ? jobs.length - 1 : i, 1)[0]).catch(console.error);
		await new Promise(setTimeout); // lets newer requests arrive
	}
	busy = false;
};
