// Start tools/serve_v9.py first. Uses only the fictional demo.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';
import assert from 'node:assert/strict';
import { setTimeout as wait } from 'node:timers/promises';

const base='http://127.0.0.1:8769';
const dir=mkdtempSync(join(tmpdir(),'v9-chrome-'));
const chrome=spawn(process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  ['--headless=new','--remote-debugging-port=0','--enable-unsafe-swiftshader','--no-first-run',
   '--user-data-dir='+dir,'about:blank'],{stdio:['ignore','ignore','pipe']});
const timeout=setTimeout(()=>{chrome.kill();process.exit(1)},180000);
let ws;
try {
  let port;
  for await (const chunk of chrome.stderr.iterator({destroyOnReturn:false})) {
    port=String(chunk).match(/DevTools listening on ws:\/\/127.0.0.1:(\d+)/)?.[1];
    if(port) break;
  }
  assert(port);
  const pages=await (await fetch('http://127.0.0.1:'+port+'/json')).json();
  ws=new WebSocket(pages.find(p=>p.type==='page').webSocketDebuggerUrl);
  await once(ws,'open');
  let id=0;
  const pending=new Map();
  ws.onmessage=e=>{
    const msg=JSON.parse(e.data);
    pending.get(msg.id)?.(msg.result);
    pending.delete(msg.id);
  };
  const call=(method,params)=>new Promise(resolve=>{
    pending.set(++id,resolve);
    ws.send(JSON.stringify({method,params,id}));
  });
  const js=async expression=>{
    const r=await call('Runtime.evaluate',{expression,returnByValue:true});
    assert(!r.exceptionDetails,JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  const until=async expr=>{
    for(let i=0;i<240;i++){if(await js(expr))return;await wait(400)}
    throw Error(expr);
  };
  await call('Page.navigate',{url:base});
  await until("document.querySelector('#v9-check') && !document.querySelector('#door-help').disabled");
  await js("document.querySelector('[data-view=rescuer]').click();document.querySelector('#preset-senior-dog').click();document.querySelector('#analyze-btn').click()");
  await until("!document.querySelector('#v9-check').hidden");
  const risk="document.querySelector('#metric-risk').textContent";
  const old=await js(risk);
  await js("document.querySelector('#v9-check').click()");
  await until("!document.querySelector('#v9-check').disabled");
  const status=await js("document.querySelector('#v9-status').textContent");
  assert.match(status,/V9 is active/);
  assert(await js("document.querySelector('#copy-link-btn').disabled"));
  console.log(old,await js(risk),status);
  await js("document.querySelector('#v9-check').click()");
  assert.equal(await js(risk),old);
  assert(await js("!document.querySelector('#copy-link-btn').disabled"));
  await js(`(async()=>{
    const data=new DataTransfer();
    for (const name of ['fictional-dog.webp','max.webp']){
      const blob=await (await fetch('/assets/'+name)).blob();
      data.items.add(new File([blob],name,{type:'image/webp'}));
    }
    document.querySelector('#v9-gallery').files=data.files;
    document.querySelector('#v9-check').click();
  })()`);
  await until("document.querySelector('#v9-status').textContent.includes('2 photo')");
  console.log('Gallery',await js(risk));
  await js("document.querySelector('#v9-check').click()");
  assert.equal(await js("document.querySelector('#v9-gallery').files.length"),0);
  await js("window.fetch=async()=>{throw Error('offline')};document.querySelector('#v9-check').click()");
  await until("document.querySelector('#v9-status').textContent.includes('unavailable')");
  assert.equal(await js(risk),old);
  console.log('PASS local V9, return to browser and offline fallback');
} finally {
  clearTimeout(timeout);
  ws?.close();
  chrome.kill();
  await wait(800);
  rmSync(dir,{recursive:true,force:true,maxRetries:5});
}
