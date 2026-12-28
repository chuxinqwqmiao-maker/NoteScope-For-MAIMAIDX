/** Run in a disposable install of @deepseek-ai/dsh, without a user profile or provider. */
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {readFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import assert from 'node:assert/strict'

const app=resolve(process.argv[2])
const anchor=join(resolve(process.argv[3]),'package.json')
const host=createRequire(anchor)
const req=createRequire(host.resolve('@deepseek-ai/dsh/package.json'))
const dsh=k=>req('@deepseek-ai/'+k)
const version=dsh('dsh/package.json').version
const boot=dsh('dsh-app-boot')
const yaml=createRequire(req.resolve('@deepseek-ai/dsh-app-boot'))('yaml')
const pkg=JSON.parse(readFileSync(join(app,'package.json'),'utf8'))
const patches=boot.bundlePatchFiles(pkg.dsh.bundle)
const entries=boot.composeEntries(patches.map(file=>yaml.parse(readFileSync(join(app,file),'utf8'))))
assert.equal(entries.length,1)
assert.equal(entries[0].name,pkg.name)
assert.match(pkg.name,/^dsh-[a-z-]+$/)
assert(!pkg.scripts)
const {Context}=dsh('cordis')
const ctx=new Context()
const fibers=[]
async function attach(mod){
  const fiber=ctx.plugin(mod)
  fibers.push(fiber)
  await fiber.await()
}
for(const key of ['NOTESCOPE_HOME','NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_JUDGE_MODEL','NOTESCOPE_DX_MODEL','DSH_HOME','CODEX_HOME']){
  assert(process.env[key], 'Only run this in an isolated testing environment')
}
try {
  await attach(dsh('dsh-system-prompt').default)
  await attach(dsh('dsh-tools').default)
  await attach(dsh('dsh-commands').default)
  ctx.provide('agents')
  ctx.set('agents',{})
  let vision=true, saved=0
  // Test both capability routes. Do not contact a provider or persist pictures.
  ctx.provide('llm')
  ctx.set('llm',{async resolveModelInfo(){return {inputModalities:vision?['image','text']:['text']}}})
  ctx.provide('attachments')
  ctx.set('attachments',{async saveImages(images){
    saved+=images.length
    return images.map((image,i)=>({id:'synthetic-'+i}))
  }})
  const plugin=await import(pathToFileURL(join(app,pkg.main)))
  // Emulate the CLI entry passed to an installed bundle.
  const prior=process.argv[1]
  process.argv[1]=join(req.resolve('@deepseek-ai/dsh/package.json'),'..','lib','bin.js')
  try {await attach(plugin)} finally {process.argv[1]=prior}
  const tools=ctx.tools.definitions()
  assert.equal(tools.length,20)
  const messages=[]
  const agent={session:{id:'isolated',requestHeader:()=>({config:{provider:'fixture',model:'fixture'}})},
      followup:msg=>messages.push(msg)}
  const cmd=ctx.commands.view(agent).get('ns').definition
  const invoke=rawInput=>cmd.handler({agent,rawInput,attachments:[]})
  assert.equal((await invoke('doctor')).kind,'success')
  assert.equal((await invoke('help')).kind,'success')
  assert.equal(messages.length,0)
  assert.equal((await invoke('test "/tmp/合成 片段.mp4"')).kind,'success')
  const text=messages.at(-1).content.at(-1).text
  assert(text.includes('notescope_ready')&&text.includes('notescope_chart')&&text.includes('notescope_test'))
  assert(text.includes('保留手元原声')&&!text.includes('默认补入同版音乐'))
  assert(!text.includes('token_budget='))
  assert.equal((await invoke('test "/tmp/合成 片段.mp4" budget:27000')).kind,'success')
  assert.match(messages.at(-1).content.at(-1).text,/token_budget=27000/)
  assert.equal((await invoke('test --music "/tmp/合成 片段.mp4"')).kind,'error')
  assert.equal(messages.length,2)
  assert.equal((await invoke('"/tmp/普通手元.mp4"')).kind,'success')
  assert.match(messages.at(-1).content.at(-1).text,/notescope_ready.*notescope_test.*mode=test/)
  for(const legacy of ['analyzeByAI','practice'])
    assert.equal((await invoke(legacy+' "/tmp/合成.mp4"')).kind,'error')
  assert.equal(messages.length,3)
  const exec=async(name,args={})=>{
    const tool=ctx.tools.get('mcp__notescope__notescope_'+name)
    const execution={agent,signal:new AbortController().signal}
    const value=await tool.execute(args,execution)
    const content=tool.output.render(args,value)
    return {data:JSON.parse(value.content[0].text),raw:value.content,
      projected:tool.projectContent(execution,{value,content,isError:false})}
  }
  const info=(await exec('info')).data
  assert.equal(info.platform,'DSHA')
  assert.equal(info.chart_download,true)
  const check=await exec('vision')
  assert.equal(check.raw[1].type,'image')
  assert.equal(check.projected[1].type,'image')
  assert.equal(saved,1)
  vision=false
  const noVision=await exec('vision')
  assert.equal(noVision.projected[1].type,'text')
  assert.match(noVision.projected[1].text,/image unavailable/)
  assert.equal(saved,1)
  const ready=(await exec('ready')).data
  assert.equal(ready.ready,true)
  assert.equal(ready.method,'onnx_only')
  console.log(JSON.stringify({version,tools:tools.length,doctor:true,model:ready.method,
    commands:messages.length,images:saved,textOnly:'rejected'}))
} finally {
  for(const fiber of fibers.reverse())await fiber.dispose()
}
assert(!ctx.tools)
