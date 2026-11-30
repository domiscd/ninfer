// Box Finder: one image and one thing to find, answered by a System One Box question and a
// companion presence Noul. Request building, answer checks and box geometry live here; the page
// only draws. Only the encoded pixels the page shows cross the request boundary.
const BoxSession = (() => {
  // TypeSafe's recommended longest side. Larger pictures are downscaled before upload.
  const MAX_SIDE=1568;
  const REFERENCE='box-finder-image';
  // A Box always answers, so presence comes from the companion Noul.
  const PRESENT=0.5;
  const EDGES=['top','bottom','left','right'];

  function fit(width,height,max=MAX_SIDE){
    if(!(width>0&&height>0))throw new Error('The image has no pixels.');
    const scale=Math.min(1,max/Math.max(width,height));
    return {width:Math.max(1,Math.round(width*scale)),height:Math.max(1,Math.round(height*scale)),scale};
  }
  function asset(dataURL){
    const [,type,data]=/^data:image\/(png|jpeg);base64,(.+)$/.exec(String(dataURL))||[];
    if(!data)throw new Error('The image is not a PNG or JPEG data URL.');
    return {type:'image',format:type==='jpeg'?'jpg':'png',data_base64:data};
  }
  function request(model,target,dataURL){
    const thing=String(target??'').trim();
    if(!thing)throw new Error('Type what to find.');
    return {model,state:REFERENCE,assets:{[REFERENCE]:asset(dataURL)},questions:{
      box:{type:'box',instructions:thing},
      present:{type:'noul',instructions:`Does the image show ${thing}?`,
        criteria:{true:`${thing} is visible in the image.`,false:`Nothing in the image matches ${thing}.`}}}};
  }
  function decode(body){
    const box=body?.answers?.box,present=body?.answers?.present;
    if(box?.type!=='box'||!box.box||typeof box.box!=='object')throw new Error('The API returned no Box answer.');
    const edges={};
    for(const edge of EDGES){
      const value=box.box[edge];
      if(typeof value!=='number'||!Number.isFinite(value)||value<0||value>1)
        throw new Error(`The box ${edge} edge is not a fraction between 0 and 1.`);
      edges[edge]=value;
    }
    if(!(edges.left<edges.right&&edges.top<edges.bottom))throw new Error('The box edges are out of order.');
    const confidence=box.confidence;
    if(confidence!==null&&(typeof confidence!=='number'||!Number.isFinite(confidence)||confidence<0||confidence>1))
      throw new Error('The API returned a box confidence outside 0–1.');
    if(present?.type!=='noul'||typeof present.noul!=='number'||!Number.isFinite(present.noul)||present.noul<0||present.noul>1)
      throw new Error('The API returned no presence probability.');
    return {box:edges,confidence,present:present.noul,usage:body.usage||{}};
  }
  // Edges are fractions of the sent image from its top-left corner.
  function pixels(box,width,height){
    return {x:box.left*width,y:box.top*height,width:(box.right-box.left)*width,height:(box.bottom-box.top)*height};
  }
  const percent=value=>Math.round(value*100)+'%';
  // Two different questions, kept apart: presence (the Noul) says whether the target is there at
  // all; the Box confidence only says how precisely the model placed the edges of whatever it
  // boxed, so it is shown as edge certainty and never as a match score.
  function certainty(answer){
    return answer.confidence==null?'edge certainty not given':'edge certainty '+percent(answer.confidence);
  }
  function verdict(answer){
    const found=answer.present>=PRESENT;
    return {found,title:found?'FOUND':'PROBABLY NOT HERE',detail:`${percent(answer.present)} present · ${certainty(answer)}`};
  }
  // The caption drawn on the box: the target and its presence, with a question mark when absent.
  function caption(target,answer){
    return `${target}${answer.present>=PRESENT?'':'?'} · ${percent(answer.present)} present`;
  }
  async function find(endpoint,model,target,dataURL,transport={}){
    const wire=request(model,target,dataURL);
    const {body,ms,fail}=await SystemOne.post(endpoint,wire,transport);
    try {return {...decode(body),ms,body,request:wire};}
    catch(error){throw fail(error.message,'response',body);}
  }
  // The request as shown on the page: the image's base64 is cut to a prefix and its length.
  function abbreviated(wire){
    return {...wire,assets:Object.fromEntries(Object.entries(wire.assets).map(([key,value])=>
      [key,{...value,data_base64:value.data_base64.slice(0,48)+`… [${value.data_base64.length} base64 characters]`}]))};
  }
  return {MAX_SIDE,REFERENCE,PRESENT,fit,asset,request,decode,pixels,certainty,verdict,caption,find,abbreviated};
})();
