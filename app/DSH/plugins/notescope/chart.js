'use strict';
function simai(text){
 let first=Number(text.match(/&first\s*=\s*([-\d.]+)/i)?.[1])||0;
 let levels=Array.from(text.matchAll(/&inote_(\d+)\s*=([^&]*)/gi)).map(m=>({id:m[1],text:m[2].trim()})).filter(x=>x.text&&x.text!=='E');
 if(!levels.length&&!text.includes('&'))levels=[{id:0,text}];
 return levels.map(l=>{
  const lv=text.match(new RegExp('&lv_'+l.id+'\\s*=\\s*([^\\r\\n&]+)'))?.[1];
  return {name:'inote_'+l.id+(lv?' · Lv '+lv:''),raw:l.text,first}
 })
}
function parseLevel({raw,first}){
 let notes=[],t=first,bpm=120,div=4,step=null,warn=0;
 function duration(str,slide){
  let [d1,d2]=str.split('##'),delay=slide?60/bpm:0;
  if(d2!==undefined){delay=+d1;str=d2}
  let a=str.split('#'),speed=bpm;
  if(a.length>1){if(a[0])speed=+a[0];str=a.at(-1)}
  let [x,y]=str.split(':'),dt=y===undefined?+x:240/speed*(+y/+x);
  return Number.isFinite(dt+delay)&&dt>=0&&delay>=0?dt+delay:0
 }
 for(let unit of raw.replace(/\|\|[^\r\n]*/g,'').replace(/\s+/g,'').split(',')){
  if(/^E$/i.test(unit))break;
  unit=unit.replace(/\(([\d.]+)\)/g,(_,s)=>{if(+s>0)bpm=+s;return ''})
   .replace(/\{(#?)([\d.]+)\}/g,(_,hash,num)=>{if(+num>0){step=hash?+num:null;if(!hash)div=+num}return ''});
  let local=t;
  for(let chord of unit.split('\x60')){
   for(let n of chord.split('/')){
    if(!n)continue;
    if(/^[1-8]{2,}$/.test(n)){for(let k of n)notes.push({t:local,k:+k,type:'tap'});continue}
    let m=n.match(/^([ABDE][1-8]|C[12]?|[1-8])/);
    if(!m){warn++;continue}
    const head=m[1],touch=/^[A-E]/.test(head),k=head[0]==='C'?0:+head.at(-1);
    let body=n.slice(head.length),hold=body.includes('h'),slide=/[-<>^vszpqVwW]/.test(body.replace(/\[.*?\]/g,''));
    let len=0,to=k,paths=[],br=/^[bx$?!]*b/.test(body)||(!slide&&body.includes('b'));
    if(slide||hold){
     for(let part of body.split('*')){
      let matches=Array.from(part.matchAll(/\[([^\]]+)\]/g)),dt=0;
      for(let j=0;j<matches.length;j++)dt+=duration(matches[j][1],slide&&j===0);
      // 3simai accepts a momentary HOLD such as 1h without brackets.
       const instantaneous=hold&&!slide&&/^[bx]*h[bx]*$/.test(part);
       if(matches.length>1||(!matches.length&&!instantaneous))warn++;
      if(slide){
       // A branch after * is another scoring tail. A chain and a single w
       // each have just one judgement, even when several lanes light up.
       const route=part.replace(/\[.*?\]/g,'').replace(/[bx$?!]/g,'');
       const key=+(route.match(/[1-8]/g)?.at(-1)||k);
       const shape=/w[1-8]$/i.test(route)?'wifi':'normal';
       // Retain the explicit wait before movement, including simai's
       // custom seconds##duration syntax. No timing is inferred for missing data.
       const firstSpan=matches[0]?.[1],wait=firstSpan===undefined?null:
        (firstSpan.includes('##')?Number(firstSpan.split('##')[0]):60/bpm);
       paths.push({key,dt,wait,br:/\]b|[1-8]b\[/.test(part),route,shape});
       if(dt>=len)to=key
      }
      len=Math.max(len,dt)
     }
    }
    const noHead=slide&&/[?!]/.test(body);
    notes.push({t:local,k,zone:touch?head:null,type:hold?'hold':touch?'touch':slide?'slide':br?'break':'tap',len,to,tails:paths.length,br,paths,noHead});
   }
   local+=1/128
  }
  t+=step??(240/bpm/div)
 }
 if(!notes.length||notes.some(n=>!Number.isFinite(n.t)||Math.abs(n.t)>1e6))throw Error('谱面没有可读取的音符，或时间格式不支持');
 return {notes,warn}
}
function csvPosition(key,zone=''){
 const label=(zone||key).trim().toUpperCase().replace(/区$/,'');
 if(/^(?:[ABDE][1-8]|C[12]?)$/.test(label)){
  const k=label.startsWith('C')?0:+label.at(-1);
  if(zone&&/^[0-8]$/.test(key)&&+key!==k)throw Error('区域与编号不匹配');
  return {k,zone:label}
 }
 if(!/^[0-8]$/.test(label))throw Error('请检查触摸区或键位');
 return {k:+label,zone:label==='0'?'C':null}
}
function readCsv(src){
 let list=[];
 if(/^序号,(视频参考秒|距首音秒),键位,类型,部位,/.test(src.trim())){
  for(let line of src.trim().split(/\r?\n/).slice(1)){
   let [id,t,k,kind,part]=line.split(',');
   if(!isFinite(+t)||!kinds.includes(kind))throw Error('计分表格式错误');
   list.push({t:+t,...csvPosition(k),type:kind.toLowerCase(),part,br:kind==='BREAK'})
  }
  if(!list.length)throw Error('计分表为空');return list.sort((a,b)=>a.t-b.t)
 }
 for(let row of src.trim().split(/\r?\n/)){
  if(!row.trim())continue;
  let [time,key,typ='tap',length=0,to=key]=row.trim().split(/[,，\t ]+/);
  if(!isFinite(+time))continue;
  const position=csvPosition(key,/^[A-E]/i.test(to)?to:'');
  list.push({t:+time,...position,type:['tap','slide','break','hold','touch'].includes(typ.toLowerCase())?typ.toLowerCase():'tap',len:clamp(+length||0,0,3600),to:clamp(Math.round(+to||position.k),0,8)})
 }
 if(!list.length)throw Error('CSV 应包含时间（秒）、键位或触摸区');
 return list.sort((a,b)=>a.t-b.t)
}
