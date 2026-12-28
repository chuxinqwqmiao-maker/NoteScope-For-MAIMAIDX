/** Native worker lifecycle with a simulated host. No online model. */
import assert from 'node:assert/strict'
import {mkdtempSync,writeFileSync,readFileSync,mkdirSync,rmSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {randomUUID} from 'node:crypto'
import {apply} from '../../../plugins/DSH/command.mjs'
import {taskPath,registerWorkers} from '../../../plugins/DSH/workers.mjs'

const home=mkdtempSync(join(tmpdir(),'ns-workers-'))
try {
  process.env.NOTESCOPE_HOME=home
  process.env.HOME=home
  process.env.USERPROFILE=home
  process.env.DSH_HOME=join(home,'dsh')
  delete process.env.NOTESCOPE_TASK_HOME
  const hooks={},messages=[],starts=[],disposed=[],session={}
  let cmd,tool,running=0,peak=0,tick=1000,hang=false,invalid=false,cancelled=0
  const provider={continuable:true,inheritsParentContext:false,capabilities:{depthLimit:true,agentOptions:true}}
  const emit=(type,data,s=session)=>hooks['session/event'](s,{data,type,time:++tick})
  const agent={session,status:'running',followup:m=>messages.push(m),cancel(){cancelled++}}
  const exec={agent,signal:new AbortController().signal}
  const ctx={
    commands:{register(d){cmd=d}},tools:{register(d){tool=d}},on(k,f){hooks[k]=f},
    attachments:{async saveImage(opts){assert.equal(opts.mediaType,'image/jpeg');return {id:'local'}}},
    subagents:{getProvider:()=>provider,resolveMaxDepth:()=>1,async startActivation(options){
      assert.equal(options.provider,'spawn')
      assert.equal(options.parent,agent)
      assert.equal(options.delivery,'caller')
      assert.equal(options.maxDepth,1)
      assert.equal(options.agentOptions?.maxTokens,undefined)
      const role=options.label.split(' ')[1]
      assert.equal(options.prompt.length,role==='sources'?1:2)
      assert.doesNotMatch(JSON.stringify(options.prompt),/private\.mp4|sensitive/)
      const guard=hooks['tools/pre-execute']
      const check=name=>guard({name,agent:{session:{id:options.childId}}},()=>({kind:'allow'}))
      assert.equal((await check('notescope_verify')).kind,'deny')
      assert.equal((await check('web_search')).kind,role==='sources'?'allow':'deny')
      assert.equal((await check('web_search')).kind,role==='sources'?'allow':'deny')
      for(let k=0;k<12;k++)assert.equal((await check('web_search')).kind,role==='sources'?'allow':'deny')
      starts.push(options)
      running++
      peak=Math.max(peak,running)
      emit('assistant/message',{usage:{inputTokens:100,cacheReadTokens:20,outputTokens:15}},{id:options.childId})
      let structured=role==='sources'?{urls:['https://example.org/a','bad'],chart:'candidate'}:
        role==='layout'?{scene:'handcam',ring:[0,0,1,1]}:{code:'123456',decisions:[{noteId:invalid?7:4,grade:'UNCERTAIN',text_issue:'cropped'}]}
      const result=hang?new Promise(()=>{}):new Promise(resolve=>setTimeout(()=>resolve({structured,stopReason:'completed'}),10))
      return {childId:options.childId,result,async dispose(){running--;disposed.push(role)}}
    }}
  }
  apply(ctx)
  const run=rawInput=>cmd.handler({agent,rawInput})
  const go=async work=>JSON.parse(await tool.execute({work},exec))
  assert.equal(run('resume demo.mp4 budget:12').kind,'error')
  assert.equal(run('resume --solo demo.mp4 budget:10000').kind,'success')
  assert.doesNotMatch(messages.at(-1).content.at(-1).text,/delegate=true/)
  assert.equal(run('resume private.mp4 budget:9000').kind,'success')
  const id=messages.at(-1).id
  const text=messages.at(-1).content.at(-1).text
  assert.match(text,/token_budget=9000/)
  assert.match(text,/delegate=true/)
  emit('turn/start',{turn:1})
  emit('user/message',{id})
  const dir=taskPath(id)
  mkdirSync(dir,{recursive:true})
  writeFileSync(join(dir,'run'),'1')
  const doc={host:'DSH',mode:'resume',task_id:id,budget:9000,run_id:1,state:'running',saved_reviews:4,pages_sent:1,snapshot:{private:'sensitive'}}
  const saveDoc=()=>writeFileSync(join(dir,'task.json'),JSON.stringify(doc))
  saveDoc()
  const packet=role=>{
    const ticket=randomUUID().replaceAll('-','')
    const file=join(dir,'work-'+role)
    writeFileSync(file+'.json',JSON.stringify({task_id:id,role,ticket,run:1,expires:Date.now()/1000+60,
      image:role!=='sources',context:role==='judge'?{mode:'practice',items:[{noteId:4}]}:{}}))
    if(role!=='sources')writeFileSync(file+'.jpg','fixture')
    return {role,ticket}
  }
  const pair=['sources','layout'].map(packet)
  const result=await go(pair)
  assert.equal(peak,2)
  assert.equal(disposed.length,2)
  assert.equal(result.results[0].urls.length,1)
  assert.equal(result.results[1].scene,'handcam')
  assert.ok((await go(pair)).results.every(r=>r.state==='fallback'))
  assert.equal(starts.length,2)
  assert.deepEqual((await go([packet('judge')])).results[0].decisions[0],
    {noteId:4,grade:'UNCERTAIN',text_issue:'cropped'})
  provider.inheritsParentContext=true
  assert.equal((await go([packet('judge')])).results[0].state,'fallback')
  assert.equal(starts.length,3)
  provider.inheritsParentContext=false
  invalid=true
  assert.equal((await go([packet('judge')])).results[0].state,'fallback')
  invalid=false
  const counts=()=>JSON.parse(readFileSync(join(home,'usage',id+'.json'),'utf8'))
  assert.equal(counts().total_tokens,540)
  assert.equal(counts().cached_input_tokens,80)
  // Every new proof has its own ticket. No fixed cumulative ticket cap.
  for(let k=0;k<13;k++){
    const fresh=packet('judge')
    assert.equal((await go([fresh])).results[0].state,'ready')
    assert.equal((await go([fresh])).results[0].state,'fallback')
  }
  assert.equal(starts.length,17)
  assert.equal(counts().total_tokens,17*135)
  hang=true
  const pending=go([packet('judge')])
  await new Promise(resolve=>setTimeout(resolve,15))
  const before=messages.length
  run('stop')
  assert.equal((await pending).state,'paused')
  assert.equal(messages.length,before)
  assert.equal(cancelled,1)
  assert.equal(running,0)
  assert.ok(existsSync(join(dir,'pause.json')))
  emit('turn/end',{turn:1,reason:{kind:'aborted'}})
  run('resume '+id)
  assert.doesNotMatch(messages.at(-1).content.at(-1).text,/token_budget=/)
  run('resume '+id+' budget:1000')
  const resume=messages.at(-1)
  assert.notEqual(id,resume.id)
  assert.ok(resume.content.at(-1).text.includes('task_id='+id))
  assert.ok(resume.content.at(-1).text.includes('usage_id='+resume.id))
  emit('turn/start',{turn:2})
  emit('user/message',{id:resume.id})
  emit('assistant/message',{turn:2,usage:{inputTokens:901,outputTokens:100}})
  assert.equal(cancelled,2)
  assert.equal(JSON.parse(readFileSync(join(dir,'pause.json'),'utf8')).reason,'budget')
  emit('turn/end',{turn:2,reason:{kind:'aborted'}})
  doc.state='completed';saveDoc()
  assert.equal(run('resume '+id).kind,'error')
  assert.equal(run('stop').kind,'success')
  assert.equal(cancelled,2)
  // Local status works after the chat ends and never dispatches another request.
  const sent=messages.length
  const status=()=>run('status '+id).text
  Object.assign(doc,{mode:'practice',output:dir,delivery:'partial',
    collection:{status:'empty',added:0,updated:0,skipped:4,library_samples:0,reason:'等级字被裁切 4 颗。'}})
  saveDoc()
  assert.match(status(),/未找到可用成片.*\n核分 未保存摘要\n采集 empty.*跳过 4.*等级字被裁切/)
  writeFileSync(join(dir,'NoteScope.mp4'),'synthetic')
  doc.score_review={status:'mismatch',actual:98.25,needs_human:true}
  saveDoc()
  assert.match(status(),/视频 .*NoteScope\.mp4\n核分 分数不符.*实读 98\.25%.*需人工复核\n采集 empty.*库内样本 0/)
  doc.collection={status:'failed',reason:'写库失败',error:'library offline'}
  saveDoc()
  assert.match(status(),/采集 failed.*写库失败.*library offline/)
  assert.doesNotMatch(status(),/新增 0/)
  assert.equal(messages.length,sent)
  const next=()=>({kind:'allow'})
  const guard=name=>hooks['tools/pre-execute']({...exec,name},next)
  const launched=run('resume D:/demo.mp4')
  assert.equal(launched.kind,'success')
  const local=messages.at(-1).id
  emit('turn/start',{turn:3})
  emit('user/message',{id:local})
  assert.equal((await guard('pwsh')).kind,'allow')
  emit('assistant/message',{turn:3,usage:{inputTokens:150,outputTokens:20},message:{content:[
    {type:'tool-call',name:'mcp__notescope__notescope_resume',id:'begin',arguments:{task_id:local}}]}})
  const rid='f'.repeat(32)
  emit('tool/result',{turn:3,message:{toolCallId:'begin',content:[{type:'text',text:JSON.stringify({task_id:local,review_id:rid,state:'verify'})}]}})
  for(const name of ['read_image','load_workspace_dependencies','pwsh','write','mcp__notescope__notescope_inspect'])
    assert.equal((await guard(name)).kind,'deny')
  for(const name of ['mcp__notescope__notescope_verify','notescope_reconcile','notescope_task','notescope_delegate'])
    assert.equal((await guard(name)).kind,'allow')
  assert.equal((await hooks['tools/pre-execute']({agent:{session:{}},name:'pwsh'},next)).kind,'allow')
  emit('turn/end',{turn:3,reason:{kind:'completed'}})
  assert.equal((await guard('pwsh')).kind,'allow')
  const fake={task:randomUUID(),issued:new Set(),children:new Set(),budget:10000,input:0,output:0}
  const root=taskPath(fake.task)
  mkdirSync(root,{recursive:true})
  writeFileSync(join(root,'run'),'1')
  const w={role:'sources',ticket:'a'.repeat(32)}
  writeFileSync(join(root,'work-sources.json'),JSON.stringify({...w,task_id:fake.task,run:1,expires:Date.now()/1000+100,context:{}}))
  fake.budget=null
  fake.input=5000000
  registerWorkers(ctx,()=>({run:fake}),new Map(),10)
  assert.equal((await go([w])).results[0].state,'fallback')
  assert.equal(running,0)
  assert.equal(fake.partial,true)
  console.log('PASS isolated spawn, paired preparation, one-page judge, uncapped requests, usage, timeout, fallback, scoped cancellation and resume')
} finally {rmSync(home,{recursive:true,force:true})}
