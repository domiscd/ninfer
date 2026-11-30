(() => {
  const $=id=>document.getElementById(id),view=$('view'),ctx=view.getContext('2d');
  let image=null,answer=null,controller=null;
  const config=()=>({endpoint:$('endpoint').value.trim(),model:$('model').value.trim()||'jev-latest',key:$('key').value});
  const status=(text,on=false)=>{$('mode').textContent=text;$('power-label').textContent=text;$('led').classList.toggle('on',on);};
  const fault=text=>{$('fault').textContent=text||'';};
  const decodeImage=src=>new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(new Error('The browser could not decode this image.'));img.src=src;});
  const readFile=file=>new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error('The file could not be read.'));reader.readAsDataURL(file);});
  const cancel=()=>{const pending=controller;controller=null;pending?.abort();};

  // Every image is re-encoded through a canvas. The browser applies EXIF orientation when it draws,
  // so the sent JPEG is upright and carries no metadata: the box refers to exactly what is shown.
  async function adopt(source,name){
    const img=await decodeImage(source),width=img.naturalWidth||img.width,height=img.naturalHeight||img.height;
    const size=BoxSession.fit(width,height),canvas=document.createElement('canvas');
    canvas.width=size.width;canvas.height=size.height;
    const c=canvas.getContext('2d');c.fillStyle='#ffffff';c.fillRect(0,0,size.width,size.height);c.drawImage(img,0,0,size.width,size.height);
    const dataURL=canvas.toDataURL('image/jpeg',0.92);
    cancel();answer=null;
    image={dataURL,width:size.width,height:size.height,img:await decodeImage(dataURL),name};
    $('image-note').textContent=`${name} · sent as ${size.width} × ${size.height} JPEG`+(size.scale<1?` (from ${width} × ${height})`:'');
    clearReadouts();draw();$('find').disabled=false;$('clear').disabled=false;status('IMAGE LOADED');
  }
  async function load(file){
    fault('');
    if(!file||!String(file.type||'').startsWith('image/')){fault('Choose an image file: PNG, JPEG, WebP or anything else the browser opens.');return;}
    try {await adopt(await readFile(file),file.name||'pasted image');}
    catch(error){fault(error.message);status(image?'IMAGE LOADED':'READY');}
  }

  function draw(){
    $('empty').hidden=!!image;view.hidden=!image;
    if(!image)return;
    view.width=image.width;view.height=image.height;
    ctx.drawImage(image.img,0,0,image.width,image.height);
    if(!answer)return;
    const r=BoxSession.pixels(answer.box,image.width,image.height),verdict=BoxSession.verdict(answer);
    const color=verdict.found?'#ffb000':'#ff5a3c',line=Math.max(2,Math.round(Math.max(image.width,image.height)/320));
    ctx.save();
    ctx.lineWidth=line;ctx.strokeStyle=color;ctx.setLineDash(verdict.found?[]:[line*4,line*3]);
    ctx.fillStyle=verdict.found?'rgba(255,176,0,0.14)':'rgba(255,90,60,0.12)';
    ctx.fillRect(r.x,r.y,r.width,r.height);ctx.strokeRect(r.x,r.y,r.width,r.height);
    const label=BoxSession.caption(answer.target,answer);
    const font=Math.max(13,Math.round(Math.max(image.width,image.height)/48));
    ctx.setLineDash([]);ctx.font=`600 ${font}px "Kode Mono", monospace`;
    const w=ctx.measureText(label).width+font*0.8,h=font*1.5;
    const x=Math.min(Math.max(0,r.x),Math.max(0,image.width-w)),y=r.y-h>=0?r.y-h:Math.min(image.height-h,r.y+r.height);
    ctx.fillStyle=color;ctx.fillRect(x,y,w,h);ctx.fillStyle='#120b02';ctx.fillText(label,x+font*0.4,y+font*1.08);
    ctx.restore();
  }
  function clearReadouts(){
    $('verdict').textContent='—';$('verdict-detail').textContent=image?'Type what to find, then FIND.':'Load an image to begin.';
    for(const id of ['present','certainty','edge-top','edge-bottom','edge-left','edge-right','pixel-box','latency','vision-tokens','tokens'])$(id).textContent='—';
    $('request-wire').textContent='No request yet.';$('response-wire').textContent='No response yet.';
  }
  function show(result){
    const verdict=BoxSession.verdict(result),r=BoxSession.pixels(result.box,image.width,image.height);
    $('verdict').textContent=verdict.title;$('verdict-detail').textContent=verdict.detail;
    $('present').textContent=Math.round(result.present*100)+'%';
    $('certainty').textContent=result.confidence==null?'not given':Math.round(result.confidence*100)+'%';
    for(const edge of ['top','bottom','left','right'])$('edge-'+edge).textContent=result.box[edge].toFixed(3);
    $('pixel-box').textContent=`${Math.round(r.x)}, ${Math.round(r.y)} · ${Math.round(r.width)} × ${Math.round(r.height)} px`;
    $('latency').textContent=result.ms.toFixed(0)+' ms';
    $('vision-tokens').textContent=Number.isInteger(result.usage.vision_tokens)?String(result.usage.vision_tokens):'not reported';
    $('tokens').textContent=`${result.usage.input_tokens??'—'} / ${result.usage.output_tokens??'—'}`;
    $('request-wire').textContent=JSON.stringify(BoxSession.abbreviated(result.request),null,2);
    $('response-wire').textContent=JSON.stringify(result.body,null,2);
  }
  async function find(){
    if(!image||controller)return;
    fault('');
    const target=$('target').value.trim();
    if(!target){fault('Type what to find.');return;}
    const {endpoint,model,key}=config(),token=new AbortController();
    controller=token;$('find').disabled=true;status('LOCATING',true);
    try {
      const result=await BoxSession.find(endpoint,model,target,image.dataURL,{apiKey:key,signal:token.signal});
      if(controller!==token)return;
      answer={...result,target};draw();show(result);status(BoxSession.verdict(result).title);
    } catch(error) {
      if(controller!==token||error.name==='AbortError')return;
      fault(error.message);status('REQUEST FAILED');
      if(error.receipt?.request)$('request-wire').textContent=JSON.stringify(BoxSession.abbreviated(error.receipt.request),null,2);
      $('response-wire').textContent=error.receipt?.response==null?'No response.':JSON.stringify(error.receipt.response,null,2);
    } finally {
      if(controller===token){controller=null;$('find').disabled=!image;}
    }
  }
  // A synthetic scene with a deliberately small target, drawn locally.
  function sample(){
    const canvas=document.createElement('canvas');canvas.width=960;canvas.height=640;
    const c=canvas.getContext('2d');
    c.fillStyle='#24303a';c.fillRect(0,0,960,640);c.fillStyle='#5b4632';c.fillRect(0,430,960,210);
    c.fillStyle='#c8372d';c.beginPath();c.arc(230,330,95,0,Math.PI*2);c.fill();
    c.fillStyle='#2f6fd6';c.fillRect(420,250,190,180);
    c.fillStyle='#3a9d4f';c.beginPath();c.moveTo(720,430);c.lineTo(860,430);c.lineTo(790,300);c.closePath();c.fill();
    c.fillStyle='#ffd23c';c.beginPath();
    for(let i=0;i<10;i++){const a=-Math.PI/2+i*Math.PI/5,radius=i%2?9:22;c.lineTo(842+radius*Math.cos(a),96+radius*Math.sin(a));}
    c.closePath();c.fill();
    $('target').value='the small yellow star';
    return adopt(canvas.toDataURL('image/png'),'sample scene').catch(error=>fault(error.message));
  }

  $('file').addEventListener('change',event=>load(event.target.files?.[0]));
  for(const zone of [$('drop'),$('viewer')]){
    zone.addEventListener('dragover',event=>{event.preventDefault();$('drop').classList.toggle('over',true);});
    zone.addEventListener('dragleave',()=>$('drop').classList.toggle('over',false));
    zone.addEventListener('drop',event=>{event.preventDefault();$('drop').classList.toggle('over',false);load(event.dataTransfer?.files?.[0]);});
  }
  document.addEventListener('paste',event=>{
    const item=[...(event.clipboardData?.items||[])].find(entry=>String(entry.type).startsWith('image/'));
    if(item){event.preventDefault();load(item.getAsFile());}
  });
  $('target').addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();find();}});
  $('find').addEventListener('click',find);
  $('sample').addEventListener('click',sample);
  $('clear').addEventListener('click',()=>{cancel();image=null;answer=null;fault('');$('image-note').textContent='No image loaded.';clearReadouts();draw();$('find').disabled=true;$('clear').disabled=true;status('READY');});
  $('find').disabled=true;$('clear').disabled=true;clearReadouts();draw();
})();
