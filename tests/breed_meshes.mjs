import assert from 'node:assert/strict';
import { breedList, breedSpec } from '../app/src/breeds.js';
import { buildCat } from '../app/src/cat.js';
import { buildDog } from '../app/src/dog.js';

let count = 0;
for (const type of [1,2]) {
  const build = type === 1 ? buildDog : buildCat;
  for (const {BreedName:breed,BreedID:id} of breedList(type)) {
    if (process.argv.length > 2 && !process.argv.slice(2).includes(breed)) continue;
    if (id !== 999) assert.equal(breedSpec(breed,type).id,id);
    for (const stand of [true,false]) {
      const label = [type,breed,stand].join('/');
      const m = await build({breed,stand,c1:2,c2:7,c3:0,age:stand?36:2,fur:2,health:1},.4);
      if (type === 2) {
        const tailless = ['Cymric','Manx'].includes(breed);
        assert.equal(m.hasTail,!tailless,label);
        assert.equal(Boolean(m.tail?.pos.length),!tailless,label);
        if (tailless) assert(!m.tailLocks,label);
      }
      assert(m.body.pos.length && m.head.pos.length,label);
      for (const [part,mesh] of Object.entries(m)) {
        if (!mesh?.pos) continue;
        const key = label+'/'+part;
        assert.equal(mesh.pos.length%3,0,key);
        assert.equal(mesh.idx.length%3,0,key);
        for (const field of ['pos','nrm','col','extra']) {
          if (mesh[field]) assert(mesh[field].every(Number.isFinite),key+'/'+field);
        }
        const n = mesh.pos.length/3;
        assert(mesh.idx.every(i=>i<n),key);
      }
      count++;
    }
    console.log(count,breed);
  }
}
assert(count > 0);
console.log('Mesh builds passed',count);
