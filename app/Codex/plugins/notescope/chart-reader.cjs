const fs=require('fs'),vm=require('vm'),input=JSON.parse(fs.readFileSync(0,'utf8'));
const src=['chart.js','scoring.js'].map(n=>fs.readFileSync(__dirname+'/'+n,'utf8')).join('\n');
const read=vm.runInNewContext(src+`
function clamp(a,b,c){return Math.min(c,Math.max(a,b))}
(input)=>{
 let notes,warn=0,slot=null,generic=false;
 if(input.csv)notes=readCsv(input.text);
 else {
 const text=input.text.replace(/\\|\\|[^\\r\\n]*/g,'');
 const raw=!text.includes('&');
 const levels=simai(text).filter(x=>{
  const body=x.raw.replace(/\\([^)]{0,32}\\)|\\{[^}]{0,32}\\}/g,'');
  return raw||/[1-8C]/i.test(body.split(/(?:^|,)\\s*E\\s*(?:,|$)/i)[0]);
 });
 const id=x=>Number(x.name.match(/^inote_(\\d+)/)[1]);
 // A single inote_1 is also used as an unranked interchange format.
 // Older callers supplied 5 by default. Do not invent an inote_5 for it.
 generic=!raw&&levels.length===1&&id(levels[0])===1;
 const matches=levels.filter(x=>raw||input.level==null||id(x)===input.level||
                               (generic&&(input.ranked||input.level===5)));
 if(matches.length!==1||(!raw&&id(matches[0])>999))
  throw Error('Select level: '+levels.map(n=>n.name).join(','));
 const l=matches[0];
 if(!raw)slot=id(l);
 ({notes,warn}=parseLevel(l))
 }
 return {items:makeSheet(notes).items,warn,slot,generic}
}`);
process.stdout.write(JSON.stringify(read(input)));
