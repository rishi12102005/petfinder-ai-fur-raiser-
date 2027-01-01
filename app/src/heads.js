// What sets one breed's head, back and coat apart beyond its measured proportions. A breed that is
// not named here keeps the plain head and back.
const pick = (table, name) => (table.find(([, pattern]) => pattern.test(name)) || [''])[0];

const DOG_HEADS = [
	['egg', /^(Bull Terrier)$/],
	['brachy', /Pug|English Bulldog|French Bulldog|Pekingese|Boston Terrier|Shih Tzu|Japanese Chin|Affenpinscher/],
	['square', /[Mm]astiff|Boxer|Rottweiler|Great Dane|Saint Bernard|Bulldog|Shar Pei|Newfoundland|Mountain Dog|Black Mouth|Staffordshire|Pit Bull|Chow Chow/],
	['apple', /Chihuahua|Toy Fox|Maltese|Silky|Yorkshire/],
	['brick', /Airedale|Schnauzer|Scottish|Wirehaired|Fox Terrier|Irish Terrier|Wheaten|Glen of Imaal|^Terrier$/],
	['wedge', /^(Collie|Greyhound|Whippet|Afghan Hound|Irish Wolfhound|Doberman Pinscher|Bedlington Terrier|Shetland.*|Manchester Terrier|Miniature Pinscher|German Pinscher|.*Poodle)$/],
	['hound', /Basset|Beagle|Bloodhound|Coonhound|Spaniel|Setter|Foxhound|Harrier|Pointer|^Hound$|Dachshund|Weimaraner/],
	['fox', /Shepherd|Husky|Spitz|Corgi|Shiba|Akita|Samoyed|Pomeranian|Kelpie|Basenji|Vallhund|Kai Dog|Cattle|Papillon|Heeler|Border Collie/],
];

/**
 * Head shapes. skull: width and height. stop: size of the brow. bridge: thickness of the muzzle at
 * its root and tip. tip: width and depth of the muzzle end. drop: how far the muzzle starts above
 * its end. jowl: hanging lips. dome: a rounder crown.
 */
const SHAPES = {
	'': { skull: [1, 1], stop: 0.13, bridge: [0.18, 0.16], tip: [0.35, 0.23], drop: 0.03, jowl: 0, dome: 0 },
	egg: { skull: [0.86, 1.02], stop: 0.02, bridge: [0.3, 0.19], tip: [0.27, 0.2], drop: 0.16, jowl: 0, dome: 0 },
	brachy: { skull: [1.05, 1.04], stop: 0.14, bridge: [0.15, 0.13], tip: [0.28, 0.19], drop: -0.06, jowl: 0.42, dome: 0.45 },
	square: { skull: [1.08, 0.97], stop: 0.11, bridge: [0.17, 0.21], tip: [0.43, 0.25], drop: -0.04, jowl: 1, dome: 0 },
	apple: { skull: [1.04, 1.1], stop: 0.11, bridge: [0.12, 0.09], tip: [0.23, 0.16], drop: 0.02, jowl: 0, dome: 0.7 },
	brick: { skull: [0.84, 1], stop: 0.08, bridge: [0.23, 0.23], tip: [0.3, 0.25], drop: 0, jowl: 0, dome: 0 },
	wedge: { skull: [0.83, 0.9], stop: 0.05, bridge: [0.2, 0.11], tip: [0.22, 0.17], drop: 0.05, jowl: 0, dome: 0 },
	hound: { skull: [0.9, 1.06], stop: 0.12, bridge: [0.21, 0.2], tip: [0.34, 0.26], drop: 0.03, jowl: 0.6, dome: 1 },
	fox: { skull: [0.98, 0.92], stop: 0.09, bridge: [0.2, 0.09], tip: [0.24, 0.17], drop: 0.04, jowl: 0, dome: 0 },
};
export const dogHead = (name) => SHAPES[pick(DOG_HEADS, name)];

/** Sighthounds and Bedlingtons arch over the loin; German Shepherds slope down to the hips. */
export const dogBack = (name) => ({
	arch: /Greyhound|Whippet|Bedlington|Afghan|Wolfhound/.test(name) ? .3 : 0,
	slope: /German Shepherd|^Shepherd$/.test(name) ? 1 : 0,
	folds: /Shar Pei/.test(name),
});

// Colour words on the form are broad, so a breed keeps its own shade of the colour chosen. A red
// shade applies to "Golden" only, and nothing changes "Cream", so the choice still shows.
const SHADES = [
	['#b35a24', [3], /Shiba|Finnish|Irish Terrier|Basenji|Rhodesian|Miniature Pinscher/],
	['#c59c6c', [3, 4], /Great Dane|[Mm]astiff|Pug|Boxer|Whippet|Greyhound|French Bulldog|Chihuahua|Black Mouth|Malinois|Laekenois/],
	['#dbc08a', [3, 4], /Wheaten|Norfolk|Glen of Imaal|Border Terrier|Afghan|Pekingese|German Spitz|^Spitz$/],
	['#e0b25c', [3, 4], /Golden|Cocker|Labrador|^Retriever$|Lowchen/],
];
export const dogShade = (name, colour) => (SHADES.find(([, on, pattern]) => on.includes(colour) && pattern.test(name)) || [''])[0];

/** How spotted breeds differ: round spots, flecked, large patches or speckles. */
export const dogSpots = (name) => (/Dalmatian/.test(name) ? 'round' : /Shorthaired|Bluetick/.test(name) ? 'flecked'
	: /Setter/.test(name) ? 'speckled' : 'patched');
