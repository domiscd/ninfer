// Minimal DOM ports test controller behavior, not layout or browser rendering.
import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFile} from 'node:fs/promises';
const html=await readFile(new URL('../docs/box-demo.html',import.meta.url),'utf8');
const scripts=await Promise.all([...html.matchAll(/<script src="([^"]+)"/g)].map(m=>readFile(new URL('../docs/'+m[1],import.meta.url),'utf8')));
const flush=()=>new Promise(resolve=>setImmediate(resolve));
// Records drawing calls; every other context method is a no-op.
const context=calls=>new Proxy({},{get:(target,name)=>name in target?target[name]:name==='measureText'?()=>({width:40}):(...args)=>{calls.push([name,...args]);}, set:(target,name,value)=>{target[name]=value;return true;}});
class Element {
  constructor(){this.value='';this.textContent='';this.listeners={};this.hidden=false;this.disabled=false;this.classes=new Set();this.classList={toggle:(name,on)=>on?this.classes.add(name):this.classes.delete(name)};this.draws=[];this.width=0;this.height=0;}
  addEventListener(name,fn){(this.listeners[name]??=[]).push(fn);}
  fire(name,event={}){for(const fn of this.listeners[name]||[])fn({preventDefault(){},...event});}
  click(){this.fire('click');}
  getContext(){return this.ctx??=context(this.draws);}
  toDataURL(type){return type==='image/jpeg'?'data:image/jpeg;base64,SENT':'data:image/png;base64,SAMPLE';}
}
function app({status=200,body}={}){
  const nodes=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
  for(const m of html.matchAll(/<input\b[^>]*id="([^"]+)"[^>]*>/g))nodes.get(m[1]).value=m[0].match(/\bvalue="([^"]*)"/)?.[1]||'';
  const document=new Element();document.getElementById=id=>{assert.ok(nodes.has(id),id);return nodes.get(id);};document.createElement=()=>new Element();
  class Image {set src(value){this.source=value;this.naturalWidth=2000;this.naturalHeight=1000;queueMicrotask(()=>this.onload());}get src(){return this.source;}}
  class FileReader {readAsDataURL(file){this.result='data:image/png;base64,ORIGINAL-'+file.name;queueMicrotask(()=>this.onload());}}
  const calls=[];
  const answer=body??{model:'qwen3.8-27b',answers:{box:{type:'box',box:{top:0.2,bottom:0.6,left:0.1,right:0.35},confidence:0.82},present:{type:'noul',noul:0.97}},usage:{input_tokens:1300,output_tokens:22,vision_tokens:1054}};
  const sandbox=vm.createContext({document,Image,FileReader,performance,AbortController,AbortSignal,Math,
    fetch:async(url,init)=>{calls.push({url,init});return {ok:status<400,status,text:async()=>JSON.stringify(answer)};}});
  scripts.forEach(source=>vm.runInContext(source,sandbox));
  return {$:id=>nodes.get(id),document,calls};
}
const photo={type:'image/png',name:'kitchen.png'};

test('a loaded image is re-encoded, sent as an asset with a Box and drawn with its answer',async()=>{
  const ui=app();
  assert.equal(ui.$('find').disabled,true);
  ui.$('file').fire('change',{target:{files:[photo]}});await flush();
  assert.equal(ui.$('image-note').textContent,'kitchen.png · sent as 1568 × 784 JPEG (from 2000 × 1000)');
  assert.equal(ui.$('find').disabled,false);assert.equal(ui.$('view').hidden,false);
  ui.$('target').value='the red mug';ui.$('find').click();await flush();
  assert.equal(ui.calls.length,1);
  const sent=JSON.parse(ui.calls[0].init.body);
  assert.equal(ui.calls[0].init.headers['TypeSafe-Danger-Zone-Images'],'true');
  assert.equal(sent.questions.box.type,'box');assert.equal(sent.questions.box.instructions,'the red mug');
  assert.equal(sent.questions.present.type,'noul');
  assert.deepEqual(Object.values(sent.assets),[{type:'image',format:'jpg',data_base64:'SENT'}]);
  assert.equal(ui.$('verdict').textContent,'FOUND');assert.equal(ui.$('verdict-detail').textContent,'97% present · edge certainty 82%');
  assert.equal(ui.$('present').textContent,'97%');assert.equal(ui.$('certainty').textContent,'82%');
  const captions=ui.$('view').draws.filter(([name])=>name==='fillText').map(([,text])=>text);
  assert.deepEqual(captions,['the red mug · 97% present']);
  assert.equal(ui.$('edge-right').textContent,'0.350');assert.equal(ui.$('pixel-box').textContent,'157, 157 · 392 × 314 px');
  assert.equal(ui.$('vision-tokens').textContent,'1054');assert.equal(ui.$('tokens').textContent,'1300 / 22');
  assert.match(ui.$('request-wire').textContent,/\[4 base64 characters\]/);assert.match(ui.$('response-wire').textContent,/"box"/);
  const strokes=ui.$('view').draws.filter(([name])=>name==='strokeRect');
  assert.equal(strokes.length,1);assert.deepEqual(strokes[0].slice(1).map(Math.round),[157,157,392,314]);
  assert.equal(ui.$('mode').textContent,'FOUND');
});

test('missing input and non-images fail without a request',async()=>{
  const ui=app();
  ui.$('file').fire('change',{target:{files:[{type:'text/plain',name:'notes.txt'}]}});await flush();
  assert.match(ui.$('fault').textContent,/Choose an image file/);assert.equal(ui.$('find').disabled,true);
  ui.$('drop').fire('drop',{dataTransfer:{files:[photo]}});await flush();
  assert.equal(ui.$('find').disabled,false);
  ui.$('target').value='   ';ui.$('find').click();await flush();
  assert.equal(ui.$('fault').textContent,'Type what to find.');assert.equal(ui.calls.length,0);
});

test('a pasted image loads and Enter finds; a rejected call shows TypeSafe detail',async()=>{
  const ui=app({status:400,body:{detail:{error_type:'api_usage_error',message:'Box questions are not turned on.'}}});
  ui.document.fire('paste',{clipboardData:{items:[{type:'image/png',getAsFile:()=>photo}]}});await flush();
  assert.equal(ui.$('find').disabled,false);
  ui.$('target').value='the red mug';ui.$('target').fire('keydown',{key:'Enter'});await flush();
  assert.equal(ui.calls.length,1);
  assert.match(ui.$('fault').textContent,/HTTP 400: Box questions are not turned on/);
  assert.equal(ui.$('mode').textContent,'REQUEST FAILED');assert.match(ui.$('response-wire').textContent,/api_usage_error/);
  ui.$('clear').click();
  assert.equal(ui.$('find').disabled,true);assert.equal(ui.$('view').hidden,true);assert.equal(ui.$('mode').textContent,'READY');
});

test('the sample scene loads with a small target already named',async()=>{
  const ui=app();
  ui.$('sample').click();await flush();
  assert.equal(ui.$('target').value,'the small yellow star');
  assert.match(ui.$('image-note').textContent,/^sample scene · sent as/);
});
