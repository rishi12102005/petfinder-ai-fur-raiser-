// Built by tools/build_breeds.py from docs/breed_research/. Edit those, not this file.
// Every breed that occurs in the training data, with the shape numbers the 3D models are built from.
const DOGS = `__DOGS__`;
const CATS = `__CATS__`;

const NUMBERS = [, 'leg,body,girth,chest,tuck,neck,size,head,skull,muzzle,muzzleW,earSize', 'leg,body,girth,size,neck,skull,muzzle,cheek,earSize'];
const WORDS = [, 'ear,tail,coat,pattern', 'head,ear,tail,coat,pattern'];

const parse = (text, type) => new Map(text.split('\n').map((row) => {
	const [id, name, numbers, ...rest] = row.split('|');
	const keys = WORDS[type].split(',');
	const spec = { id: Number(id), name };
	numbers.split(',').forEach((v, i) => { const key = NUMBERS[type].split(',')[i]; spec[key] = key === 'size' ? Number(v) : v / 100; });
	keys.forEach((key, i) => { spec[key] = rest[i]; });
	const [flags, eye, nose, coat] = rest.slice(keys.length);
	Object.assign(spec, {
		wrinkle: flags.split('w').length - 1, beard: flags.includes('b'), topknot: flags.includes('k'),
		ruff: flags.includes('r'), feather: flags.includes('f'), polydactyl: flags.includes('t'), eye: `#${eye}`, nose: `#${nose}`, fixed: coat ? `#${coat}` : '',
	});
	return [name, spec];
}));

const TABLES = [, parse(DOGS, 1), parse(CATS, 2)];
const COMMON = [, 'Mixed Breed', 'Domestic Short Hair'];

// 'Other breed' stays for drafts and links made before every breed was listed.
export const breedList = (type) => [...TABLES[type].values(), { id: 999, name: 'Other breed' }]
	.map((s) => ({ BreedID: s.id, Type: type, BreedName: s.name }));
/** The named breed, or the everyday animal of that kind when the name is not listed. */
export const breedSpec = (name, type) => TABLES[type].get(name) || TABLES[type].get(COMMON[type]);
