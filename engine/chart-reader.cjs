const fs=require('fs'),vm=require('vm'),input=JSON.parse(fs.readFileSync(0,'utf8'));
const src=['chart.js','scoring.js'].map(n=>fs.readFileSync(__dirname+'/'+n,'utf8')).join('\n');
const read=vm.runInNewContext(src+`
function clamp(a,b,c){return Math.min(c,Math.max(a,b))}
(input)=>{
 let notes,warn=0;
 if(input.csv)notes=readCsv(input.text);
 else {
 let levels=simai(input.text);
 let l=levels.find(x=>x.name.startsWith('inote_'+input.level+' ')||x.name==='inote_'+input.level)||(levels.length===1?levels[0]:null);
 if(!l)throw Error('Select level: '+levels.map(n=>n.name).join(','));
 ({notes,warn}=parseLevel(l))
 }
 return {items:makeSheet(notes).items,warn}
}`);
process.stdout.write(JSON.stringify(read(input)));
