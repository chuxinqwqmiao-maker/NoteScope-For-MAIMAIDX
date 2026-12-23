"""Practice owns both the label receipt and the video job, even on a score mismatch."""
from pathlib import Path
import subprocess
import calibrate, focused, session_store as store, workflow

SAMPLE_NOTICES={'limit':'已达本轮复核上限，未补页。','requested':'仅复核指定编号，未补页。',
                'no_candidate':'没有可补审的独立候选。','no_miss_hint':'仅快慢模式没有可补审的 MISS 线索。',
                'sent':'已用完一页补采。','failed':'补采取图失败。'}


def sample_page(j):
    # One bounded, independent request for readable text, never a second pass.
    if not j.get('focused') or j.get('sample_page') or j.get('score_finished'):return
    if any(calibrate.eligible(j,i,v) for i,v in j['final'].items()):return
    if j.get('limited') or j['pages_sent']>=focused.MAX_PAGES or j['splits']>=focused.MAX_SPLITS:
        j['sample_status']='limit'
        return
    if j.get('requested'):
        j['sample_status']='requested'
        return
    start,end=j['window']
    candidates=[]
    for r in j['rows']:
        i=r['i']
        if i in j['reviewed_ids'] or i in j['verified_ids'] or i in j['final'] or 'slide' in r:continue
        hits=j.get('signals',{}).get(i,[])
        miss=bool(r.get('miss_hint')) or any(h.get('grade')=='MISS' for h in hits)
        if j['judge_display']=='fast_late' and not miss:continue
        # Prefer isolated text candidates, away from unstable lead-in/out footage.
        priority=(not miss,not bool(hits),bool(r.get('nearby') or r.get('rivals')),r.get('kind')!='TAP',
                  abs(r['q']-(start+end)/2))
        candidates.append((priority,i,r['q']))
    chosen=[]
    for _,i,t in sorted(candidates):
        if all(abs(t-other)>.32 for _,other in chosen):chosen.append((i,t))
        if len(chosen)==focused.PAGE:break
    if not chosen:
        j['sample_status']='no_miss_hint' if j['judge_display']=='fast_late' else 'no_candidate'
        return
    j.pop('current_segment',None)
    j['sample_page']=True
    try:
        page=workflow.reopen(j,[i for i,_ in chosen],'采集清晰等级文字，提交后自动导出')
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        j['sample_status']='failed'
        j['sample_error']=str(exc)[:200]
        return
    j['sample_status']='sent'
    j['pages_sent']+=1
    return page


def empty_reason(j,result):
    reasons=result.get('skip_reasons',{})
    details='、'.join(f'{label} {reasons[k]} 颗' for k,label in calibrate.SKIP_LABELS.items() if reasons.get(k))
    reason='没有可入库的等级文字框。' if j['judge_display']!='fast_late' else '仅快慢模式没有可独立标框的清晰 MISS。'
    if details:reason+=details+'。'
    reason+=SAMPLE_NOTICES.get(result.get('sampling'),'')
    if j.get('sample_error'):reason+=' '+j['sample_error']
    if reasons.get('cropped'):reason+='请核对圆屏取景和判定字中心。'
    return reason


def receipt(j):
    import practice_db
    if not j.get('collection') or j['collection'].get('status')=='failed':
        j.pop('collection',None)
        try:
            calibrate.collect(j)
        except Exception as exc:
            # A locked library must not prevent video delivery. Keep evidence for retry.
            return dict(status='failed',error=str(exc)[:300],reason='写库失败，保留复核证据。')
    result=j['collection']
    if j.get('sample_status'):result['sampling']=j['sample_status']
    if result['added']+result['updated']:
        result.update(status='written',reason='已写入已复核的文字框。')
    elif result['unchanged'] or result['protected']:
        details=[]
        if result['unchanged']:details.append(f"重复 {result['unchanged']} 颗")
        if result['protected']:details.append(f"人工标注保护 {result['protected']} 颗")
        result.update(status='unchanged',reason='、'.join(details)+'，未新增或更新。')
    else:
        result.update(status='empty',reason=empty_reason(j,result))
    try:result['library_samples']=practice_db.stats()['samples']
    except Exception:result['library_samples']=None
    return result


def describe(out,collection):
    out['collection']=collection
    if out['state']=='running':
        out.update(next_action='status',delivery='rendering',
                   instruction='已启动正式导出。仅用 notescope_status 查询此 job，不要重复 render。')
    elif out['state']=='done':
        video=Path(out['folder'])/'NoteScope.mp4'
        if not video.is_file() or not video.stat().st_size:
            out.update(state='failed',error='正式视频缺失。')
        else:
            out.update(video_file=str(video),next_action='done',
                       delivery='complete' if collection.get('status')=='written' else 'partial',
                       instruction='报告视频路径、核分状态、实际新增和更新数。无写入须说明原因，不能宣称采集成功。')
    if out['state'] in ('failed','paused'):
        out.update(delivery=out['state'],next_action='stop',instruction='保留断点，报告导出状态和入库回执。')
    return out,None


def deliver(j,data,handler):
    if store.stopped(j):return dict(state='paused',stopped=True,review_id=j['id']),None
    if 'score_review' not in j:workflow.recheck(j)
    data.setdefault('score_review',store.score_summary(j['score_review']))
    if j.get('export_job'):
        current,_=handler('notescope_status',dict(job=j['export_job']))
        return describe(dict(data,**current),j['collection'])
    store.checkpoint(j)
    collection=receipt(j)
    j['collection']=collection
    store.checkpoint(j)
    root=j.get('practice_output') or str(Path(j['task_dir'])/'exports')
    args=dict(video=j['m']['video'],scene=j['params']['scene'],review_id=j['id'],mode='practice',output_dir=root)
    try:
        preview,_=handler('notescope_render',dict(args,preview=True))
        if preview['state']!='done':
            if preview['state']=='failed':j['export_error']=preview.get('error') or '预览失败'
            return describe(dict(data,**preview),collection)
        if store.stopped(j):return dict(state='paused',stopped=True,collection=collection,review_id=j['id']),None
        result,_=handler('notescope_render',args)
        j['export_job']=result['job']
        result['preview_file']=str(Path(preview['folder'])/'preview.png')
    except Exception as exc:
        result=dict(state='paused' if store.stopped(j) else 'failed',error=str(exc)[:500])
    if result['state']=='failed':j['export_error']=result.get('error') or '导出失败'
    return describe(dict(data,**result),collection)


def execute(handler,name,x):
    import model_review as model
    j=model.sessions.get(x.get('review_id'))
    if j and j['mode_name']=='practice' and name=='notescope_render' and not x.get('preview'):
        if not j.get('score_finished'):raise ValueError('采集请先 finish，之后自动导出。')
        if j.get('export_job'):return deliver(j,dict(review_id=j['id'],mode='practice'),handler)
    if j and j['mode_name']=='practice' and name=='notescope_reconcile' and x.get('action')=='finish':
        if j.get('export_job'):return deliver(j,dict(review_id=j['id'],mode='practice'),handler)
        if j.get('export_error'):raise ValueError('导出已失败，请用原任务 UUID 恢复。')
        import core
        fields={k:x[k] for k in ('max_combo','combo','rank') if k in x}
        if fields and j.get('whole_chart'):
            core.set_result(dict(notes=j['project']['notes']),fields)
            j['params'].update(fields)
    data,pic=handler(name,x)
    if name=='notescope_status' and not pic and data.get('task_id'):
        import server
        if server.jobs[x['job']][2]:return data,pic
        doc=store.document(server.HOST,data['task_id'])
        if doc['mode']=='practice' and doc['snapshot'].get('collection') and doc['run_id']==server.jobs[x['job']][5]:
            if doc.get('score_review'):data.setdefault('score_review',doc['score_review'])
            if data['state']=='failed':
                store.fail_export(server.HOST,data['task_id'],doc['run_id'],data.get('error','导出失败'))
            return describe(data,doc['snapshot']['collection'])
    if name not in ('notescope_practice','notescope_reconcile','notescope_verify','notescope_task'):return data,pic
    if name=='notescope_task' and x.get('action')!='resume':return data,pic
    j=model.sessions.get(data.get('review_id'))
    if not j or j['mode_name']!='practice' or data.get('state')=='paused':return data,pic
    if name=='notescope_practice':
        if x.get('output_dir'):j['practice_output']=x['output_dir']
        return data,pic
    if name=='notescope_verify' and j.get('sample_page') and j['closed'] and not j.get('score_finished'):
        data,pic=workflow.reconcile(j,dict(action='finish'))
    if j.get('score_finished') and not pic and (name=='notescope_task' or name=='notescope_verify'
            or name=='notescope_reconcile' and x.get('action')=='finish'):
        return deliver(j,data,handler)
    return data,pic
