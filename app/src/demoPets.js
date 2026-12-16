// Invented pets for the sponsor pool view. None of them is a dataset row or a real listing.
const base = {
  Breed2: 0, Color2: 0, Color3: 0, MaturitySize: 2, FurLength: 1, Quantity: 1, Fee: 0,
  State: 41326, VideoAmt: 0, PhotoAmt: 2
};
const dog = { ...base, Type: 1, Breed1: 307, Color1: 2 };
const cat = { ...base, Type: 2, Breed1: 266, Color1: 1, MaturitySize: 1 };

export const DEMO_PETS = [
  { ...dog, Name: 'Kopi', Age: 96, Gender: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 3, PhotoAmt: 1,
    Description: 'Older dog with a hurt leg. Calm and gentle.' },
  { ...cat, Name: 'Luna', Age: 2, Gender: 2, Vaccinated: 2, Dewormed: 1, Sterilized: 2, Health: 1, PhotoAmt: 5,
    Description: 'Playful kitten rescued from a market. Eats well and uses the litter box.' },
  { ...dog, Name: 'Bruno', Age: 30, Gender: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Health: 1,
    MaturitySize: 3, Description: 'Large friendly dog looking for a home with a yard.' },
  { ...cat, Name: 'Nasi & Lemak', Age: 4, Gender: 3, Quantity: 2, Vaccinated: 2, Dewormed: 2, Sterilized: 2,
    Health: 1, Description: 'Two siblings who would love to stay together.' },
  { ...dog, Name: 'Mimi', Age: 3, Gender: 2, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Health: 1, PhotoAmt: 6,
    VideoAmt: 1, Description: 'Healthy puppy, first shots done. Very curious and good with children.' },
  { ...cat, Name: 'Tok', Age: 60, Gender: 1, Vaccinated: 3, Dewormed: 3, Sterilized: 1, Health: 2, PhotoAmt: 1,
    Description: 'Adult cat with a healing wound.' }
];
