import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFile} from 'node:fs/promises';

const sources=await Promise.all(['system-one.js','box-session.js'].map(path=>readFile(new URL('../docs/arcade/'+path,import.meta.url),'utf8')));
const {SystemOne,BoxSession:B}=vm.runInNewContext(sources.join('\n')+'; ({SystemOne,BoxSession})',{performance,AbortController,AbortSignal});
const plain=value=>JSON.parse(JSON.stringify(value));
const jpeg='data:image/jpeg;base64,/9j/4AAQSkZJRg==';
const answer=(overrides={})=>({model:'qwen3.8-27b',answers:{
  box:{type:'box',box:{top:0.2,bottom:0.6,left:0.1,right:0.35},confidence:0.82,...overrides.box},
  present:{type:'noul',noul:0.97,...overrides.present}},usage:{input_tokens:1200,output_tokens:22,vision_tokens:960}});
const reply=(body,status=200,calls=[])=>async(url,init)=>{calls.push({url,init});return {ok:status<400,status,text:async()=>JSON.stringify(body)};};

test('images fit within 1568 pixels on their longest side without upscaling',()=>{
  assert.deepEqual(plain(B.fit(4032,3024)),{width:1568,height:1176,scale:1568/4032});
  assert.deepEqual(plain(B.fit(1568,10)),{width:1568,height:10,scale:1});
  assert.deepEqual(plain(B.fit(640,480)),{width:640,height:480,scale:1});
  assert.equal(B.fit(20000,1).height,1);
  assert.throws(()=>B.fit(0,10),/no pixels/);
});

test('a data URL becomes a TypeSafe asset; other sources are refused',()=>{
  assert.deepEqual(plain(B.asset(jpeg)),{type:'image',format:'jpg',data_base64:'/9j/4AAQSkZJRg=='});
  assert.deepEqual(plain(B.asset('data:image/png;base64,iVBORw0KGgo=')),{type:'image',format:'png',data_base64:'iVBORw0KGgo='});
  for(const bad of ['https://example.com/a.png','data:image/gif;base64,R0lG','data:image/png,raw'])assert.throws(()=>B.asset(bad),/PNG or JPEG/);
});

test('the request is one Box and one presence Noul over the image named by reference',()=>{
  const wire=B.request('jev-latest','  the red mug ',jpeg);
  assert.deepEqual(Object.keys(wire).sort(),['assets','model','questions','state']);
  assert.equal(wire.state,B.REFERENCE);assert.deepEqual(Object.keys(wire.assets),[B.REFERENCE]);
  assert.deepEqual(plain(wire.questions.box),{type:'box',instructions:'the red mug'});
  assert.equal(wire.questions.present.type,'noul');assert.equal(wire.questions.present.instructions,'Does the image show the red mug?');
  assert.ok(wire.questions.present.criteria.true.includes('the red mug'));
  assert.throws(()=>B.request('jev-latest','   ',jpeg),/what to find/);
});

test('answers are checked against the Box contract',()=>{
  const decoded=B.decode(answer());
  assert.deepEqual(plain(decoded.box),{top:0.2,bottom:0.6,left:0.1,right:0.35});
  assert.equal(decoded.confidence,0.82);assert.equal(decoded.present,0.97);
  assert.equal(B.decode(answer({box:{confidence:null}})).confidence,null);
  for(const [overrides,pattern] of [
    [{box:{type:'choice'}},/no Box answer/],
    [{box:{box:{top:0.2,bottom:0.6,left:0.1,right:1.2}}},/right edge/],
    [{box:{box:{top:0.6,bottom:0.2,left:0.1,right:0.3}}},/out of order/],
    [{box:{box:{top:0.2,bottom:0.6,left:0.1}}},/right edge/],
    [{box:{confidence:1.5}},/confidence/],
    [{present:{noul:'yes'}},/presence/],
  ])assert.throws(()=>B.decode(answer(overrides)),pattern);
});

test('edges map to pixels of the sent image and presence decides the verdict',()=>{
  assert.deepEqual(plain(B.pixels({top:0.25,bottom:0.75,left:0.125,right:0.625},800,600)),{x:100,y:150,width:400,height:300});
  assert.deepEqual(plain(B.verdict({present:0.97,confidence:0.82})),{found:true,title:'FOUND',detail:'97% present · edge certainty 82%'});
  assert.deepEqual(plain(B.verdict({present:0.12,confidence:null})),{found:false,title:'PROBABLY NOT HERE',detail:'12% present · edge certainty not given'});
});

test('the caption on the box names presence, never the edge certainty',()=>{
  // A fox asked for as "dog": the model boxes it precisely, yet the dog is not there.
  const fox={present:0.15,confidence:0.99};
  assert.equal(B.caption('dog',fox),'dog? · 15% present');
  assert.equal(B.caption('the red mug',{present:0.97,confidence:0.82}),'the red mug · 97% present');
  assert.doesNotMatch(B.caption('dog',fox),/99|certain|confidence/);
});

test('find posts the call with the images header and returns the decoded answer',async()=>{
  const calls=[];
  const result=await B.find('http://127.0.0.1:18010/','jev-latest','the red mug',jpeg,{apiKey:'local-secret',fetchImpl:reply(answer(),200,calls)});
  assert.equal(calls.length,1);assert.equal(calls[0].url,'http://127.0.0.1:18010/v1/systemone');
  const {headers,body}=calls[0].init;
  assert.equal(headers['TypeSafe-Danger-Zone-Images'],'true');assert.equal(headers.Authorization,'Bearer local-secret');
  assert.deepEqual(JSON.parse(body),plain(result.request));
  assert.equal(result.present,0.97);assert.equal(result.usage.vision_tokens,960);assert.ok(Number.isFinite(result.ms));
});

test('a Box question alone also sends the images header',async()=>{
  const calls=[];
  await SystemOne.post('http://localhost',{model:'m',state:'s',questions:{b:{type:'box'}}},{fetchImpl:reply({},200,calls)});
  assert.equal(calls[0].init.headers['TypeSafe-Danger-Zone-Images'],'true');
  await SystemOne.post('http://localhost',{model:'m',state:'s',questions:{n:{type:'noul'}}},{fetchImpl:reply({},200,calls)});
  assert.equal(calls[1].init.headers['TypeSafe-Danger-Zone-Images'],undefined);
});

test('rejections keep TypeSafe detail messages and an inspectable receipt',async()=>{
  const detail={detail:{error_type:'api_usage_error',message:'Box questions are not turned on.'}};
  await assert.rejects(B.find('http://localhost','jev-latest','the mug',jpeg,{fetchImpl:reply(detail,400)}),error=>{
    assert.match(error.message,/HTTP 400: Box questions are not turned on/);
    assert.equal(error.receipt.request.questions.box.type,'box');assert.deepEqual(plain(error.receipt.response),detail);
    return true;
  });
  await assert.rejects(B.find('http://localhost','jev-latest','the mug',jpeg,{fetchImpl:reply(answer({box:{box:{}}}))}),error=>{
    assert.equal(error.kind,'response');assert.ok(error.receipt.response.answers);return true;
  });
});

test('the shown request abbreviates only the image data',()=>{
  const wire=B.request('jev-latest','the mug','data:image/jpeg;base64,'+'A'.repeat(400));
  const shown=B.abbreviated(wire),data=shown.assets[B.REFERENCE].data_base64;
  assert.match(data,/^A{48}… \[400 base64 characters\]$/);
  assert.equal(wire.assets[B.REFERENCE].data_base64.length,400);
  assert.deepEqual(plain({...shown,assets:null}),plain({...wire,assets:null}));
});
