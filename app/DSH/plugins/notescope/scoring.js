'use strict';
// Values in percentage points. Keep unrounded amounts until display.
const kinds=['TAP','HOLD','SLIDE','TOUCH','BREAK'],wt=[1,2,3,1,5];
function makeSheet(ns){
 let items=[], pairs=[];
 for(let n of ns){
  let key=n.k,kind=n.br||n.type==='break'?'BREAK':n.type==='hold'?'HOLD':n.type==='touch'?'TOUCH':n.type==='slide'&&!n.paths?'SLIDE':'TAP';
  if(!n.noHead)items.push({t:n.t,k:key,zone:n.zone||null,kind,part:n.part||(n.type==='slide'&&n.paths?'星头':n.type==='hold'?'长按':''),end:n.type==='hold'?n.t+(n.len||0):n.t});
  const head=n.noHead?null:items[items.length-1];
  for(let [ix,p] of (n.paths||[]).entries()){
   items.push({t:n.t+p.dt,k:p.key,kind:p.br?'BREAK':'SLIDE',part:'滑尾',end:n.t+p.dt,
              slide:{start:n.k,route:p.route||'',shape:p.shape||'unknown',branch:ix+1,
                     ...(Number.isFinite(p.wait)&&p.wait>=0&&p.wait<p.dt?{launch:n.t+p.wait}:{})}})
   if(head)pairs.push([items[items.length-1],head])
  }
 }
 items.sort((a,b)=>a.t-b.t);
 // Keep the actual source star through time sorting, even for forks.
 const ids=new Map(items.map((v,k)=>[v,k+1]));
 for(const [tail,head] of pairs)tail.slide.head_id=ids.get(head);
 let counts=kinds.map(k=>items.filter(n=>n.kind===k).length);
 return {items:items.map((n,i)=>({...n,id:i+1})),counts}
}
function weightSum(counts){return counts.reduce((s,n,i)=>s+n*wt[i],0)}
function cost(counts,kind,grade,part=''){
 let denom=weightSum(counts),B=counts[4],idx=kinds.indexOf(kind);
 if(idx<0||!denom||!counts[idx])return null;
 let u=100/denom;
 if(part==='滑尾' || kind==='SLIDE'){
  if(grade==='P1'||grade==='P2')return null;
  if(grade==='PERFECT')return [0,0];
 }
 if(idx===4){
  let rates={PERFECT:[.25/B,.5/B],GREAT:[u+.6/B,2.5*u+.6/B],GOOD:[3*u+.7/B],MISS:[5*u+1/B],CP:[0],P1:[.25/B],P2:[.5/B],G1:[u+.6/B],G2:[2*u+.6/B],G3:[2.5*u+.6/B]};
  let a=rates[grade];return a?[a[0],a.at(-1)]:null
 }
 let x=({PERFECT:0,GREAT:.2,GOOD:.5,MISS:1,CP:0})[grade];
 return x===undefined?null:[x*wt[idx]*u,x*wt[idx]*u]
}
const rangeText=(r,d=5)=>!r?'—':r[0].toFixed(d)+(Math.abs(r[1]-r[0])>1e-10?'–'+r[1].toFixed(d):'');
