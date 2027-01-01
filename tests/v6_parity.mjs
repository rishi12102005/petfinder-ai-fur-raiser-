import fs from 'node:fs';
import assert from 'node:assert/strict';
import {gzipSync} from 'node:zlib';
const base='data/review/v6/';
const raw=fs.readFileSync(base+'regional.json');
const {names,heads}=JSON.parse(raw);
const {features,expected}=JSON.parse(fs.readFileSync(base+'parity.json'));
let gap=0;
for(const [i,row] of features.entries()){
  const inputs=names.map(name=>{
    const [key,value]=name.split('=');
    return value===undefined ? row[key]??0 : Number(row[key]===value);
  });
  const pred=heads.slice(0,3).reduce((s,h)=>s/(1+Math.exp(-inputs.reduce((a,x,j)=>a+x*h[j+1],h[0]))),1);
  gap=Math.max(gap,Math.abs(pred-expected[i]));
}
assert(gap<1e-9);
fs.writeFileSync(base+'regional.json.gz',gzipSync(raw));
console.log(gap,features.length,gzipSync(raw).length);
