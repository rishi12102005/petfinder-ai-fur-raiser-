# Breed shapes behind the 3D models

`dogs_a.json`, `dogs_b.json` and `cats.json` hold one row for every breed name that occurs in the Adoption Prediction training data for that species: 126 for dogs and 61 for cats. Nine dog breed names also appear on cat listings by mistake and are left out of the cat list. `python tools/build_breeds.py` turns the rows into `app/src/breeds.js`.

The numbers and colours are estimates made from breed standards and breed pages, relative to a Labrador Retriever (dogs) or a domestic shorthair (cats). They are not measurements. Many sources were seen only as search results and were not opened. No text, picture or model was copied.

A grown pet on its own stands, on a body built from these numbers (`app/src/stand.js`). Puppies, kittens, groups, Max and Mochi's kittens sit. `app/src/heads.js` adds what the numbers cannot show: eight dog head shapes, an arched or sloping back, four kinds of spotted coat and a breed's own shade of fawn, wheaten, red or gold. Those groupings were written by hand from general knowledge of the breeds, not from the cited pages.

The models are soft toy-like sculptures. They show proportions, ears, tail, coat and markings; they are not likenesses of a particular animal, and close breeds look alike. Coat colour follows the form, except for breeds named after a colour and breeds whose standard allows essentially one (listed in `tools/build_breeds.py`).

The training data holds dogs and cats only, so there are no other species.
