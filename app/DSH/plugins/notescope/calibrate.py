"""Review local evidence on demand or adjudicate an explicit full read."""
from pathlib import Path
import slide_review
import secrets, math, json, copy, tempfile, shutil, collections
from PIL import Image,ImageDraw,ImageFont
import detector, core, hit_effect, dx_scan, miss_review
LABELS=detector.CLASSES+['NORMAL','UNCERTAIN']
# Only a reviewer looking at this tile can distinguish these cases. A missing
# box or an empty detector result says nothing about the rest of the video.
TEXT_ISSUES={'no_text':'复核图未见等级字','cropped':'等级字被裁切',
             'occluded':'等级字被遮挡','blurred':'等级字模糊'}
SKIP_LABELS={**TEXT_ISSUES,'unreviewed':'未复核','uncertain':'待核','normal':'只报 NORMAL',
             'shared_miss':'共用 MISS 归属待核','non_text':'仅有特效、快慢或旁证',
             'too_late':'滑尾 TOO LATE','missing_box':'已报等级但未交框',
             'missing_fresh':'核分有疑点且未确认 fresh=true','missing_frame':'证据帧缺失',
             'library_skip':'写库时跳过'}
TEXT_GUIDE='无法标框时可按所见填 text_issue（no_text 本图未见等级字、cropped 被裁切、occluded 遮挡、blurred 模糊），不确定就省略。'
def init(j,x):
    display=x.get('judge_display','auto')
    if display not in ('auto','text','fast_late'):raise ValueError('无效判定显示方式')
    j.update(judge_display=display,effect_hints={})
    detector.attach(j,x)
    j.update(stash=tempfile.TemporaryDirectory(prefix='NoteScope-'),training=bool(x.get('training',False)),final={},closed=False)
def tile(j,i,k):
    return Path(j['stash'].name)/f'{i}-{k}.png'
def capture(j,imgs,rows):
    if j['judge_display']!='text':
        for r in rows:
            i=r['i']
            hints=hit_effect.inspect(r,[imgs[i,k] for k in range(3)])
            if hints:j['effect_hints'][i]=hints
    for r in rows:
        if 'slide' in r:slide_review.inspect(r,[imgs[r['i'],k] for k in range(3)],1)
    # Reuse pre-screened entries even when their hit list is empty.
    unseen={(i,k):im for (i,k),im in imgs.items() if not j.get('screened') or i not in j['signals']}
    if unseen:detector.observe(j,unseen)
    for (i,k),im in imgs.items():
        im.save(tile(j,i,k+1),compress_level=1)

def late(j,r,times,samples,*,detect=True,keep=False):
    if not samples:return
    i=r['i']
    r['times']=r['times'][:3]+times
    if detect:
        slide_review.inspect(r,samples,4)
        hint=miss_review.candidates(r,samples)
        if hint:r['miss_hint']=hint
    if j.get('trace') and j.get('project'):
        if 'miss_cost' not in j:
            info=core.summary(j['project'])
            j['miss_cost']={k:core.cost(info,k,'MISS') for k in core.KINDS}
        if miss_review.score_hint(r,j['trace'],j['miss_cost'][r['kind']]):r['miss_change']=True
    if keep or 'slide' in r or r.get('kind')=='TOUCH' or r.get('miss_hint') or r.get('miss_change') or j.get('focused') and needs_late(j,i):
        for k,im in enumerate(samples,4):im.save(tile(j,i,k),compress_level=1)
    else:r['times']=r['times'][:3]

def needs_late(j,i):
    return (j['first'][i]['grade']=='MISS' or j['final'].get(i,{}).get('grade')=='MISS'
            or i in j['pending'] and not j.get('scan') or j.get('current_segment')
            or i in j.get('requested',[]))

def supplemental(j,rows):
    import model_review as mr
    todo=[r for r in rows if len(r['times'])==3 and (r.get('miss_change') or needs_late(j,r['i']))]
    if not todo:return
    times,imgs=mr.late_frames(j['m'],j['area'],todo,j['window'])
    for r in todo:
        i=r['i']
        late(j,r,times[i],[imgs[i,k] for k in range(len(times[i]))],detect=False,keep=True)

def late_strip(j,r):
    import model_review as mr
    width=186*(len(r['times'])-3)
    im=Image.new('RGB',(width,164),'#251843')
    d=ImageDraw.Draw(im)
    for k,t in enumerate(r['times'][3:],4):
        x=186*(k-4)
        marked=k in r.get('miss_hint',{}).get('frames',[])
        d.text((x+3,0),f'F{k}  {round((t-r["q"])*1000):+d} ms',font=mr.font(17),fill='#ffe066' if marked else 'white')
        with Image.open(tile(j,r['i'],k)) as patch:im.paste(patch,(x,23))
    return im

def loss(kind,grade):
    return grade in ('GREAT','GOOD','MISS') or (grade=='PERFECT' and kind=='BREAK')
def row_loss(row,grade):
    # The chart stores BREAK on both star heads and BREAK tails. A tail
    # PERFECT remains readable evidence but is never a paid P1/P2.
    return loss(row['kind'],grade) and not (grade=='PERFECT' and 'slide' in row)


def extra_word(r,v):
    """Only a newly read, printed pad grade or slide strip can use a non-MISS supplement."""
    k=v.get('frame')
    if (type(k)!=int or not 1<=k<=len(r.get('times',())) or v.get('grade') not in ('GREAT','GOOD')
            or v.get('fresh') is not True or any(key in v for key in ('effect','keyframe','drop_frame','shared_miss'))):
        return False
    if type(r.get('q')) not in (int,float):return False
    shift=r['times'][k-1]-r['q']
    if r.get('slide'):
        if v.get('slide_text','').split(' ')[-1]!=v['grade']:return False
        if shift<-.20:
            return (-.38<=shift and v.get('direction')=='FAST' and v.get('slide_text')=='FAST '+v['grade']
                    and not r['slide'].get('stack_ids') and r['slide'].get('shape')=='normal')
        return -.20<=shift<=.33
    return r.get('kind')=='TOUCH' and .12<=shift<=.33


def validate(r,item,display='auto'):
    item=slide_review.normalize(r,item)
    hit_effect.check_effect(item,display)
    if display=='fast_late' and item.get('box') is not None and item.get('grade')!='MISS':
        raise ValueError('仅快慢模式只能标框可见的 MISS 等级字')
    v=dict(noteId=r['i'],grade=item['grade'],frame=item.get('frame',2))
    for key in ('slide_text','slide_shape','stacked'):
        if key in item:v[key]=item[key]
    g=v['grade'];k=v['frame']
    if item.get('effect'):v['effect']=item['effect']
    if item.get('effect')=='yellow' and r.get('kind','BREAK')!='BREAK':raise ValueError('普通黄星不能记为落')
    if 'keyframe' in item:
        if not (v.get('effect') or 'drop_frame' in item) or type(item['keyframe'])!=int or item['keyframe']<0:raise ValueError('无效关键帧')
        v['keyframe']=item['keyframe']
    if 'drop_frame' in item:
        if 'keyframe' not in v or v.get('effect') or item.get('box') or display=='text':raise ValueError('遮挡交叉复核需要独立关键帧，不能标文字框或虚构星色')
        v['drop_frame']=item['drop_frame']
    if item.get('fresh') is True:v['fresh']=True
    if g not in LABELS or type(k)!=int or not 1<=k<=8 or k>len(r.get('times',range(8))):
        raise ValueError('无效判定或帧号，请使用本页实际展示的证据。')
    if k>3 and g!='MISS' and not extra_word(r,item):
        raise ValueError('F4–8 只收延迟 MISS 或 fresh=true 且可辨认的 TOUCH、星尾 GREAT / GOOD。星尾请填 slide_text。')
    if (r.get('slide') and type(r.get('q')) in (int,float) and r.get('times') and r['times'][k-1]<r['q']-.20 and row_loss(r,g)
            and not extra_word(r,item)):
        raise ValueError('提前星尾须看清 FAST 与等级小字并确认 fresh=true，不能借用星头判定。')
    if item.get('shared_miss'):
        if g!='MISS' or k<4:raise ValueError('合并 MISS 需要延迟文字证据')
        v['shared_miss']=True
    if g not in ('UNCERTAIN','NORMAL') and 'frame' not in item:raise ValueError('请标明等级文字或判定星簇所在的帧')
    if item.get('direction') is not None:
        if item['direction'] not in ('FAST','LATE') or (g in ('NORMAL','MISS','CRITICAL_PERFECT') or g=='UNCERTAIN' and r.get('kind')!='BREAK'):raise ValueError('无效快慢方向')
        v['direction']=item['direction']
    if item.get('box') is not None:
        b=item['box']
        if g not in detector.CLASSES or len(b)!=4 or not all(type(x) in (int,float) and math.isfinite(x) for x in b) or not(0<=b[0]<b[2]<=180 and 0<=b[1]<b[3]<=140 and b[2]-b[0]>=6 and b[3]-b[1]>=4):
            raise ValueError('仅清晰单个文字框可入训练集。框坐标为单张 180×140 的 x1,y1,x2,y2')
        v['box']=list(b)
    return v
def initial(j,r):
    i=r['i'];e=j['marks'].get(i,{}).get('event',{})
    v=dict(noteId=i,grade=e.get('grade','UNCERTAIN' if i in j['pending'] else 'NORMAL'),frame=2)
    if e:
        v['frame']=r['times'].index(e['t'])+1
        if e.get('effect'):v['effect']=e['effect']
        if e.get('direction'):v['direction']=e['direction']
        for key in ('slide_text','slide_shape','stacked'):
            if key in e and e[key]!='unknown':v[key]=e[key]
    return v
def reasons(j,r):
    i=r['i'];why=dx_scan.reasons(r)
    if r.get('slide_hints'):why.append('滑尾判定条，查 TOO LATE 和等级小字')
    if r.get('slide',{}).get('stack_ids'):why.append('谱面同刻同终点的多条滑尾，分别核对')
    if r.get('miss_hint'):why.append('延迟 MISS 字样候选，检查同一位置与残留')
    if r.get('miss_change'):why.append('疑似断连扣分，需确认 MISS 原字')
    if i in j['marks']:why.append('视觉掉分')
    if r.get('rivals'):why.append('同键 TAP 与 BREAK 相邻，核对判定首次出现时刻')
    hints=j['effect_hints'].get(i,{})
    if hints and (j['judge_display']=='fast_late' or any(len(v)>1 for v in hints.values())):
        why.append('判定线色彩候选，核实新星簇')
    if not j.get('focused') and 'slide' not in r and j['judge_display']=='fast_late' and r['kind']=='BREAK':why.append('核对本颗绝赞快慢和星色')
    if i in j['pending']:why.append('遮挡或不确定')
    for z in j['signals'].get(i,[]):
        if row_loss(r,z['grade']) or row_loss(r,z.get('ocr')):why.append('机器候选')
        if z.get('ocr') and z['grade']!=z['ocr']:why.append('OCR 分歧')
    if j['training'] and not j.get('focused'):why.append('训练采集')
    return list(dict.fromkeys(why))
def effect_count(j):
    return sum(bool(m['event'].get('effect')) for m in j['marks'].values())
def status(j):
    import score_review
    practice=j['mode_name']=='practice'
    return dict(score_review=score_review.brief(j.get('score_review',{})),mode=j['mode_name'],judge_display=j['judge_display'],effect_count=effect_count(j),collection=j.get('collection'),review_id=j['id'],state='score_review' if practice else 'done',**({'next_action':'check'} if practice else {}),pending_reasons=j.get('reasons',{}),reviewed=len(j['reviewed_ids']) if j.get('focused') else j['at'],total=len(j['rows']),verified=len(j.get('verified_ids',j['final'])),
                marks=len(j['marks'])+len(j.get('unassigned',[])),uncertain=sorted(j['pending']),model_id=j['model_id'],warning=j['warning'],
                notice='请继续核分后用 finish 自动入库和导出。' if practice else '复核结束。先用 notescope_reconcile 核对区间，再预览和导出。分数不符请交付结果并提示人工审核。')
def sample_skip(j,i,v):
    """One reason per skipped note, using the same gate as the sampling page."""
    if not v or v['grade']=='UNREVIEWED' or (j.get('focused') and
            (i not in j['reviewed_ids'] or i not in j['verified_ids'])):return 'unreviewed'
    if v.get('shared_miss') or (i in j['pending'] and any(
            i in e.get('candidate_ids',()) for e in j.get('unassigned',()))):return 'shared_miss'
    if v.get('text_issue') in TEXT_ISSUES:return v['text_issue']
    if v.get('slide_text')=='TOO LATE':return 'too_late'
    if v.get('effect') or 'drop_frame' in v or v.get('slide_text') in ('FAST','LATE'):return 'non_text'
    if i in j['pending'] or v['grade']=='UNCERTAIN':return 'uncertain'
    if v['grade']=='NORMAL':return 'normal'
    if 'box' not in v:return 'missing_box'
    if j.get('score_review',{}).get('needs_human') and not v.get('fresh'):return 'missing_fresh'
    if not tile(j,i,v['frame']).is_file():return 'missing_frame'

def eligible(j,i,v):
    return sample_skip(j,i,v) is None

def collect(j):
    import model_review as mr
    if 'collection' in j:return
    import practice_db
    mr.get(j['id'])
    focused=j.get('focused',False)
    rows=[]
    reasons=collections.Counter()
    for row in j['rows']:
        i=row['i']
        v=j['final'].get(i)
        reason=sample_skip(j,i,v)
        row.pop('sample_skip',None)
        if reason:
            reasons[reason]+=1
            if reason!='unreviewed':row['sample_skip']=reason
            continue
        rows.append(dict(noteId=i,decision=v,verified=True,kind=row['kind'],times=row['times'],
                         **({'slide':row['slide']} if 'slide' in row else {})))
    data=dict(mode='practice',judge_display=j['judge_display'],training=True,review_id=j['id'],source=j['stamp'],host=j['host'],
              review_scope='focused' if focused else 'full',rows=rows)
    if not focused and len(j['final'])!=len(j['rows']):raise ValueError('训练采集须逐颗完成复核')
    result=practice_db.collect(data,Path(j['stash'].name))
    if result['skipped']:reasons['library_skip']=result['skipped']
    result.update(eligible=len(rows),skipped=sum(reasons.values()),skip_reasons=dict(reasons))
    j['collection']=result

def training_guide(j):
    if not j['training']:return ''
    guide=('清晰单个等级字必须填具体 grade、frame、box=[x1,y1,x2,y2]（单张180×140像素），'
           '确认本颗新反馈才填 fresh=true。普通 PERFECT 和 CRITICAL_PERFECT 不可写成 NORMAL。'
           '仅快慢模式只框 MISS。禁止框星色、快慢、残影或猜框。')
    if j['mode_name']=='practice':guide+=TEXT_GUIDE
    if j.get('sample_page'):guide+='这是最后一页采集，提交后自动导出。'
    return guide

def focused_page(j,items,im):
    import server
    # Keep visual evidence at native tile resolution. Do not send full
    # scan traces, the entire conflict, or a duplicate first-read report.
    for item in items:
        item.pop('rivals',None)  # Already included in nearby.
        item['why']=item['why'][-2:]
        if item['first'].get('grade')=='UNREVIEWED' or item.get('previous')==item['first']:
            item.pop('first')
        item['detections']=[{k:z[k] for k in ('grade','frame','score','ocr') if k in z}
                            for z in item['detections'][:2]]
        item['score_changes']=[{k:z[k] for k in ('frame','drop') if k in z} for z in item.get('score_changes',[])]
        if item.get('miss_hint'):
            h=item['miss_hint']
            item['miss_hint']={k:h[k] for k in ('frames','shared_with') if h.get(k)}
        for key in list(item):
            if item[key] in ([],{},None,False) and key not in ('at_frame','time'):item.pop(key)
    guide='仅核本组。notescope_verify 提交图中 code 和每颗 decisions。确认本颗新反馈填 fresh=true，无掉分 NORMAL，遮挡或归属不清 UNCERTAIN。'
    if j['judge_display']!='text':
        guide+='快慢只表方向。跨帧核本键新星簇 effect，粉 pink GREAT，绿 green GOOD。绝赞按键有快慢至少落，黄 yellow 配 direction 为 PERFECT。星尾另看判定条。'
    if any('at_frame' in a for a in items):
        guide+='DX 条用 keyframe 和最近 frame 1–3。遮挡仅在同键新快慢、红灯 TAP 或黄灯 BREAK、独立扣分一致时用 drop_frame，省略 effect。'
    if any('earlier_hits' in a for a in items):
        guide+='earlier_hits 是已认领的旧判定。新判定须能区分，时间贴近且同色时核实后段的新反馈。'
    if any('late_color' in a for a in items):
        guide+='late_color 为 DX 条后段的跨帧候选。留意前黄后粉与同键红灯。核实新星色后用全局 keyframe 报告，frame 仍给最近的 1–3，判断不明留待核。'
    if any('late_times' in a for a in items):
        guide+='F4–8 可报 MISS、滑尾 TOO LATE。TOUCH 和星尾看清新出现的 GREAT/GOOD 原字也可报，填 fresh=true。星尾另填 slide_text，F1–2 提前亮条须看清 FAST 和等级，排除同键星头。非滑尾共用一处 MISS 只计一次，同键同类归属不明仅一颗报 shared_miss=true 且不标框，其余 UNCERTAIN。'
    if any('slide' in a for a in items):guide+=slide_review.GUIDE
    guide+=training_guide(j)
    segment=j.get('current_segment') or {}
    return dict(state='verify',review_id=j['id'],review_scope='focused',remaining=len(j['queue']),items=items,
                segment={k:segment[k] for k in ('at','window') if k in segment},
                mode=j['mode_name'],judge_display=j['judge_display'],instruction=guide),server.picture(im)

def tile_guide(draw,x,y,frame,font):
    # Use only the margins of the contact sheet. Never paint on training crops.
    ink='#b3c5ee'
    draw.rounded_rectangle((x+184,y+145,x+206,y+163),radius=4,fill='#46385f')
    draw.text((x+195,y+154),f'F{frame}',anchor='mm',font=font,fill='#ffde52')
    for u in (0,45,90,135,180):
        draw.line((x+u,y+141,x+u,y+145),fill=ink)
        anchor='lt' if u==0 else 'rt' if u==180 else 'mt'
        draw.text((x+u,y+149),str(u),anchor=anchor,font=font,fill=ink)
    for v in (35,70,105):
        draw.text((x+194,y+v),str(v),anchor='mm',font=font,fill=ink)

def next_page(j):
    import server,model_review as mr
    if j.get('focused'):
        if j['closed'] or not j.get('queue'):
            import workflow
            j['closed']=True
            j.pop('current_segment',None)
            return workflow.reconcile(j,{'action':'status'})
    elif j['closed']:return status(j),None
    elif j['at']!=len(j['rows']):raise ValueError('NS_REVIEW_INCOMPLETE · 先读完全部页')
    if 'queue' not in j:
        miss_review.group(j['rows'])
        j['first']={r['i']:initial(j,r) for r in j['rows']}
        j['why']={r['i']:reasons(j,r) for r in j['rows']}
        if not any(j['why'].values()):
            for pos in range(0,len(j['rows']),30):
                group=j['rows'][pos:pos+30]
                j['why'][group[len(group)//2]['i']]=['无掉分候选，按页抽查']
        j['queue']=[r for r in j['rows'] if j['why'][r['i']]]
        j['engine']=None
    if not j['queue']:
        for e in j.get('unassigned',[]):
            for i in e.get('candidate_ids',[]):
                if i in j['pending']:j['reasons'][i]='同键 MISS 仅记一次，单颗归属待核'
        if j.get('project'):
            import workflow
            workflow.recheck(j)
        j.pop('current_segment',None)
        j['closed']=True
        return status(j),None
    rows=j['queue'][:8]
    if j.get('inference'):
        # Open just this page, even when a full chart has been requested.
        import focused
        focused.materialize(j,rows)
    supplemental(j,rows)
    if 'verify_code' not in j:j['verify_code']=mr.pin()
    im=Image.new('RGB',(1320,58+math.ceil(len(rows)/2)*204),'#211542')
    d=ImageDraw.Draw(im)
    d.text((16,6),'VERIFY  '+j['verify_code']+'       180 x 140 px per tile',font=mr.font(32),fill='#ffde52')
    ruler=mr.font(12) if j['mode_name']=='practice' else None
    data=[]
    for t,r in enumerate(rows):
        i=r['i'];x=660*(t%2)+12;y=58+204*(t//2)
        d.text((x,y),f"#{i}   {slide_review.caption(r)}   {r['label']}   {r['q']:.3f}s",font=mr.font(22),fill='white')
        for k in range(1,4):
            left=x+(k-1)*208
            with Image.open(tile(j,i,k)) as patch:im.paste(patch,(left,y+32))
            if ruler:tile_guide(d,left,y+32,k,ruler)
        data.append(dict(noteId=i,kind=r['kind'],position=r['label'],time=round(r['q'],4),effect_candidates=j['effect_hints'].get(i,{}),nearby=r.get('nearby',[]),rivals=r.get('rivals',[]),why=j['why'][i],first=j['first'][i],detections=j['signals'].get(i,[])))
    evidence=[]
    for item,r in zip(data,rows):
        i=r['i']
        if 'slide' in r:
            item['slide']=r['slide']
            if r.get('slide_hints'):item['slide_hints']=r['slide_hints']['candidates']
        if i in j.get('edits',{}):item['user_decision']=j['edits'][i]
        if i in j['final']:item['previous']=j['final'][i]
        if r.get('nearby'):
            prior=[j['marks'][n['noteId']]['event'] for n in r['nearby'] if n['noteId'] in j['marks'] and n['q']<r['q']]
            if prior:item['earlier_hits']=[{key:e[key] for key in ('noteId','grade','t','keyframe') if key in e} for e in prior[-2:]]
        if len(r['times'])>3:
            item.update(late_times=r['times'][3:],miss_hint=r.get('miss_hint'),miss_change=r.get('miss_change',False))
            evidence.append((i,late_strip(j,r)))
        if 'at_frame' not in r:continue
        # Text-only practice rejects effect and lamp votes. Keep their strips
        # in the exported audit, without sending them to the focused reviewer.
        if j.get('focused') and j['mode_name']=='practice' and j['judge_display']=='text':continue
        item.update(dx=r.get('dx',{}),score_changes=r.get('score_changes',[]),at_frame=r['at_frame'])
        late_candidate=dx_scan.late_color(r)
        if late_candidate:item['late_color']=late_candidate
        if j.get('scan'):strip=dx_scan.proof(j['scan'],r)
        elif tile(j,i,'dx').is_file():
            with Image.open(tile(j,i,'dx')) as saved:strip=saved.convert('RGB')
        else:continue
        evidence.append((i,strip))
    if len(rows)==1 and j.get('focused'):
        width=max([660]+[126+min(1190,strip.width) for _,strip in evidence])
        im=im.crop((0,0,width,im.height))
    if evidence:
        extended=Image.new('RGB',(im.width,im.height+sum(strip.height+7 for _,strip in evidence)),'#191633')
        extended.paste(im)
        y=im.height
        for i,strip in evidence:
            ImageDraw.Draw(extended).text((12,y+48),'#'+str(i),font=mr.font(24),fill='white')
            if strip.width>1190:strip.thumbnail((1190,141))
            extended.paste(strip,(126,y))
            y+=strip.height+7
        im=extended
    if j.get('focused'):return focused_page(j,data,im)
    guide=slide_review.GUIDE if any('slide' in r for r in rows) else ''
    guide+=hit_effect.guide(j['judge_display'])
    guide+=(
        '当前会话视觉自动复判本页全部编号，用 notescope_verify 提交图中数字和 decisions，无需用户参与。'
        '按谱面编号、键位和时间核实归属。'
        'F4–8 可核延迟 MISS，TOUCH 和星尾也可核新出现的 GREAT/GOOD，须填 fresh=true 并读原字，星尾另填 slide_text。提前星尾须实读 FAST 和等级。'
        '分数和断连只作提示。'
        '非滑尾 miss_hint.shared_with 可能共用一处文字，只记一次。'
        '确认归属时填 fresh=true。'
        '同键同类归属不清时仅选一个清晰补帧报 MISS 和 shared_miss=true，不标框，其余相关候选填 UNCERTAIN。'
        '下方 DX 条每帧底部为同键实体灯。'
        '遮挡时看残星、灯变化、同键新旧、顶屏扣分，不能仅凭灯或分数定级。'
        '用 keyframe 提交 DX 条全局 F 编号，frame 仍给最接近的 1–3。'
        '若星色被遮挡，只在确认该键新反馈与实读顶屏独立扣分一致时，传 fresh=true、keyframe 和 drop_frame（score_changes 中的 frame），省略 effect。'
        '仅限绝赞黄灯配快慢或 TAP 红灯配快慢，不明确留 UNCERTAIN。'
        '人改意见需保留。'
        'effect_candidates 是颜色候选帧号，须目视确认星簇。'
        'nearby 为同键近邻，rivals 为相邻异类。'
        '只有确认本颗新出现的等级字或星簇才能填 fresh=true，不能确定归属填 UNCERTAIN。'
        '文字与推理冲突以原图为准。'
        '看不清填 UNCERTAIN，明确无掉分可填 NORMAL。'
    )
    guide+=training_guide(j) if j['training'] else '清晰单字样可加 box，坐标相对单张小图。'
    return dict(state='verify',segment=j.get('current_segment'),review_id=j['id'],remaining=len(j['queue']),items=data,warning=j['warning'],
                mode=j['mode_name'],judge_display=j['judge_display'],instruction=guide),server.picture(im)
def _can_replay(j):
    import session_store
    return bool(j.get('focused') and j.get('mode_name') in ('practice','analyzeByAI','resume')
                and not j.get('delegate') and not j.get('closed') and not j.get('completed')
                and not j.get('score_finished') and j.get('queue') and j.get('verify_code')
                and not session_store.stopped(j))


def verify(j,x):
    # Re-render the current in-memory page, never advance it or expose the image code in JSON.
    if 'replay' in x and type(x['replay']) is not bool:
        raise ValueError('replay 应为布尔值')
    if x.get('replay'):
        if set(x)!={'review_id','replay'} or x['review_id']!=j['id'] or not _can_replay(j):
            raise ValueError('NS_REPLAY_INVALID · 仅可凭 review_id 和 replay=true 重看当前未提交页')
        data,pic=next_page(j)
        data['replayed']=True
        return data,pic
    before=j.get('verify_code')
    try:
        result,pic=_submit(j,x)
    except ValueError as exc:
        if before and before==j.get('verify_code') and _can_replay(j):
            exc.notescope_replay=dict(review_id=j['id'],replay=True)
        raise
    if result.get('state')=='verify' and not pic and _can_replay(j):
        result.update(replay_args=dict(review_id=j['id'],replay=True),
                      instruction='请按当前图提交 code 和 decisions。图未显示时，仅按 replay_args 重看当前页。')
    return result,pic


def _submit(j,x):
    import model_review as mr
    if j.get('cancel') or j.get('stop_file') and Path(j['stop_file']).is_file():
        raise ValueError('NS_TASK_STOPPED · 当前任务已停止，未提交判定。')
    if j['mode_name']=='test':raise ValueError('独立测试禁止视觉补判')
    if j.get('focused') and not j['closed'] and 'verify_code' in j and 'code' not in x and not x.get('decisions'):
        return dict(state='verify',review_id=j['id'],instruction='已返回本组原图，请提交 code 和 decisions。'),None
    if j['closed'] or 'code' not in x and not x.get('decisions'):return next_page(j)
    if 'verify_code' not in j or str(x.get('code',''))!=j['verify_code']:raise ValueError('NS_VERIFY_CODE · 请查看当前 VERIFY 图片')
    rows={r['i']:r for r in j['queue'][:8]}
    decisions=x.get('decisions',[])
    if len(decisions)!=len(rows) or any(type(a.get('noteId'))!=int for a in decisions) or {a['noteId'] for a in decisions}!=set(rows):
        raise ValueError('本页每个编号须恰好核验一次')
    votes=[validate(rows[v['noteId']],v,j['judge_display']) for v in decisions]
    if j['mode_name']=='practice':
        for item,v in zip(decisions,votes):
            if 'text_issue' not in item:continue
            issue=item['text_issue']
            if not isinstance(issue,str) or issue not in TEXT_ISSUES or 'box' in v:
                raise ValueError('text_issue 仅用于无法标框的复核图。'+TEXT_GUIDE)
            v['text_issue']=issue
    conflicts={}
    # Authoritative edits must participate in de-duplication, including
    # when a conflicting suggestion is rejected during evidence checks.
    human=set(j.get('edits',{}))|j.get('prior_human',set())
    for idx,v in enumerate(votes):
        i=v['noteId']
        if i in human:votes[idx]=j.get('edits',{}).get(i) or j['final'][i]
    definitive={v['noteId'] for v in votes if v['noteId'] in human and v['grade']!='UNCERTAIN'}
    previous=[e for e in j.get('unassigned',[]) if not e.get('candidate_ids')
              or not set(e['candidate_ids'])<=definitive]
    claimed={v['noteId'] for v in votes if v['grade']=='MISS'}
    keep=[e for e in previous if not claimed.intersection(e.get('candidate_ids',[]))]
    for idx,v in enumerate(votes):
        i=v['noteId']
        if i in human:continue
        if v.get('shared_miss'):
            if miss_review.conflicts(rows[i],dict(v,fresh=True),votes,{k:a for k,a in j['marks'].items() if k not in rows},keep):
                raise ValueError('请核对同一次 MISS 的重复证据')
            keep.append(miss_review.shared_event(j,rows[i],v,votes))
            conflicts[i]='同键 MISS 已计一次，单颗待核'
            votes[idx]=dict(noteId=i,grade='UNCERTAIN',frame=2)
            continue
        if 'keyframe' in v:
            reason=dx_scan.validate(rows[i],v)
            if not reason and 'drop_frame' in v:
                r=rows[i]
                drop=next(z['drop'] for z in r['score_changes'] if z.get('frame')==v['drop_frame'])
                lo,hi=core.cost(core.summary(j['project']),r['kind'],v['grade'])
                if not lo-.000105<=drop/10000<=hi+.000105:reason='顶屏实读与遮挡旁证不一致'
                if any(value.get('drop_frame')==v['drop_frame'] and i!=value['noteId'] for value in list(j['final'].values())+votes):
                    reason='单独扣分帧已用于其他遮挡判定'
        else:
            reason=hit_effect.reason(rows[i],j['effect_hints'].get(i,{}),v)
            if v.get('effect')=='yellow':
                with Image.open(tile(j,i,v['frame'])) as frame:
                    if not hit_effect.yellow(frame):reason='未见清晰黄色绝赞星簇，需补充关键帧'
        if 'slide' not in rows[i] and j['judge_display']!='text' and v.get('grade') in ('PERFECT','NORMAL','CRITICAL_PERFECT'):
            r=rows[i]
            late=dx_scan.late_color(r)
            if late and r.get('score_changes') and (v.get('effect')=='yellow' or not v.get('fresh')):
                reason=reason or '前后星色冲突，核对 DX 条后段、灯与同键残留'
        if 'slide' in rows[i]:
            reason=reason or slide_review.reason(rows[i],v,j['judge_display'])
        elif j['judge_display']=='fast_late' and not v.get('effect') and 'drop_frame' not in v:
            if v['grade'] in ('GREAT','GOOD','PERFECT','CRITICAL_PERFECT'):
                reason='仅快慢模式缺少可核实的等级证据'
            elif rows[i]['kind']=='BREAK' and v['grade']=='NORMAL' and (not v.get('fresh') or rows[i].get('score_changes')):
                reason='黄色星簇不能区分绝赞等级'
        if v['grade']=='UNCERTAIN' and 'slide' not in rows[i] and rows[i]['kind']=='BREAK' and v.get('fresh') and v.get('direction'):
            reason='本颗绝赞出现快慢，至少已落，颜色待核'
        reason=reason or miss_review.conflicts(rows[i],v,votes,{k:a for k,a in j['marks'].items() if k not in rows},keep)
        if mr.ambiguous(rows[i],v):reason='同键 TAP 与 BREAK 的判定帧归属不清'
        if rows[i].get('kind')=='TOUCH' and v['frame']>3 and extra_word(rows[i],v):
            moment=rows[i]['times'][v['frame']-1]
            if any(o['i']!=i and o.get('kind')=='TOUCH' and o['label']==rows[i]['label']
                   and moment-.22<o['q']<=moment+.075 for o in j['rows']):
                reason='相邻同区 TOUCH 的延迟字样归属不清'
        if reason:
            conflicts[i]=reason
            votes[idx]=dict(noteId=i,grade='UNCERTAIN',frame=min(v['frame'],3))
    marks={i:v for i,v in j['marks'].items() if i not in rows}
    pending=j['pending']-set(rows)
    ans=[v for v in votes if row_loss(rows[v['noteId']],v['grade'])]
    overlap={}
    subset,un=mr.record(dict(marks=marks,verify=True),rows,ans,
        [v['noteId'] for v in votes if v['grade']=='UNCERTAIN'],conflicts=overlap,protected=human)
    if overlap:
        conflicts.update(overlap)
        for k,v in enumerate(votes):
            i=v['noteId']
            if i not in overlap:continue
            if i in j['final']:j.setdefault('prior_ai',{}).setdefault(i,j['final'][i])
            votes[k]=dict(noteId=i,grade='UNCERTAIN',frame=min(v['frame'],3))
    resolved={i for i,m in subset.items() if m['event']['grade']=='MISS'}
    resolved.update(i for e in keep for i in e.get('candidate_ids',[]))
    for e in previous:
        candidates=set(e.get('candidate_ids',[]))
        if not claimed.intersection(candidates):continue
        if not resolved.intersection(candidates):keep.append(e)
    j['unassigned']=keep
    j['marks']={**marks,**subset};j['pending']=pending|un
    for i in rows:j['reasons'].pop(i,None)
    j['reasons'].update(conflicts)
    for i in rows.keys() & human:
        if i in subset:subset[i]['event']['origin']='manual_review'
        if i not in j.get('edits',{}):continue
        j.setdefault('applied_edits',set()).add(i)
        old=j['final'].get(i)
        if old and old['grade']!='UNREVIEWED' and i not in j.get('prior_human',set()):
            j.setdefault('prior_ai',{}).setdefault(i,old)
    j['final'].update({v['noteId']:v for v in votes})
    if 'verified_ids' in j or j.get('focused'):j.setdefault('verified_ids',set()).update(rows)
    if j.get('focused'):
        j.setdefault('reviewed_ids',set()).update(rows)
        j.get('retry_ids',set()).difference_update(rows)
        for e in keep:
            for i in e.get('candidate_ids',[]):
                if i in j['pending']:j['reasons'][i]='同键 MISS 仅记一次，单颗归属待核'
    if j.get('current_segment'):
        j.setdefault('segment_history',[]).append(dict(segment=j['current_segment'],decisions=votes))
    del j['queue'][:len(rows)]
    j.pop('verify_code')
    if j.get('focused') and j.get('chain') and not j.get('sample_page') and not j['queue']:
        import workflow,session_store
        j.update(closed=True)
        j.pop('current_segment',None)
        session_store.checkpoint(j)
        result,pic=workflow.reconcile(j,dict(action='next'))
        if conflicts:result['pending_last_page']=conflicts
        return result,pic
    result,pic=next_page(j)
    if conflicts:result['pending_last_page']=conflicts
    return result,pic
def save_proof(j,r,dst):
    i=r['i'];out=dst/f'{i}-dx.jpg'
    if j.get('scan'):
        dx_scan.proof(j['scan'],r).save(out,quality=94)
        k=j['final'].get(i,{}).get('keyframe')
        if k is not None:dx_scan.tile(j['scan'],r,k).save(dst/f'{i}-key.png')
    elif tile(j,i,'dx').is_file():
        shutil.copyfile(tile(j,i,'dx'),out)
        k=j['final'].get(i,{}).get('keyframe')
        if k is not None:
            x=(k-max(0,r['at_frame']-3))*98
            with Image.open(out) as saved:
                if x<0 or x+96>saved.width:raise ValueError('修订关键帧超出存档，请重新扫描')
                saved.crop((x,18,x+96,138)).save(dst/f'{i}-key.png')

def copy_frames(j,r,dst,verified):
    # A resumed project may refer to prior evidence still in its parent.
    # Never decode unrelated notes just to create a complete frame folder.
    i=r['i']
    if j.get('focused') and not verified:return False
    names=[f'{i}-{k}.png' for k in range(1,len(r['times'])+1)]
    src=Path(j['stash'].name)
    if not all((src/name).is_file() for name in names):
        if not j.get('source_folder'):
            if not j.get('focused'):raise ValueError(f'复核图缺失 #{i}')
            return False
        src=Path(j['source_folder'])/'frames'
        if not all((src/name).is_file() for name in names):return False
        if 'at_frame' in r:
            for name in (f'{i}-dx.jpg',f'{i}-key.png'):
                if (src/name).is_file():shutil.copyfile(src/name,dst/name)
    elif 'at_frame' in r:
        save_proof(j,r,dst)
    for name in names:shutil.copyfile(src/name,dst/name)
    return True

def save(j,p,folder):
    if j['mode_name']=='test':
        import neural
        return neural.save(j,p,folder)
    if 'collection' in j:
        (folder/'collection.json').write_text(json.dumps(j['collection'],ensure_ascii=False,indent=2),'utf8')
    start,end=p['window'];dst=folder/'frames';dst.mkdir()
    rows=[]
    for r in j['rows']:
        i=r['i']
        if not start<=r['q']<end:continue
        final=j['final'].get(i,j['first'][i])
        verified=i in j.get('verified_ids',j['final'])
        captured=copy_frames(j,r,dst,verified)
        row=dict(noteId=i,kind=r['kind'],position=r['label'],times=r['times'],q=r['q'],first=j['first'][i],
                 model=j['signals'].get(i,[]),decision=final,reasons=j['why'][i],verified=verified,captured=captured,
                 effect_candidates=j['effect_hints'].get(i,{}),nearby=r.get('nearby',[]),rivals=r.get('rivals',[]),pending_reason=j.get('reasons',{}).get(i))
        if r.get('sample_skip') in SKIP_LABELS:row['initial_skip']=SKIP_LABELS[r['sample_skip']]
        for key in ('slide','slide_hints'):
            if key in r:row[key]=r[key]
        if i in j.get('applied_edits',set()) or i in j.get('prior_human',set()):row['human']=True
        if i in j.get('prior_ai',{}):row['ai']=j['prior_ai'][i]
        if 'at_frame' in r:
            row.update(dx=r.get('dx',{}),at_frame=r['at_frame'],score_changes=r.get('score_changes',[]))
            row['dx_captured']=(dst/f'{i}-dx.jpg').is_file()
        if r.get('miss_hint'):row['miss_hint']=r['miss_hint']
        if r.get('miss_change'):row['miss_change']=True
        rows.append(row)
    report=dict(review_scope='focused' if j.get('focused') else 'full',
                reviewed=len(j['reviewed_ids']) if j.get('focused') else j['at'],verified=sum(r['verified'] for r in rows),
                revision=j.get('revision',0),score_check=p.get('model_review',{}).get('score_check'),schema=core.CALIBRATION_SCHEMA,app_version=core.APP_VERSION,review_id=j['id'],source=p['source_stamp'],model_id=j['model_id'],
                parent=j.get('parent'),segment_history=j.get('segment_history',[]),host=j['host'],mode=j['mode_name'],judge_display=j['judge_display'],warning=j['warning'],window=[start,end],training=j['training'],rows=rows)
    if j.get('original_trace') or j.get('previous_trace'):
        (folder/'prior-score-trace.json').write_text(json.dumps(j.get('original_trace') or j.get('previous_trace')),'utf8')
    if j.get('screened'):
        import local_review
        report.update(local_screened=j['screened'],local_only=local_review.count(j))
    if j['mode_name']=='practice' and j.get('collection'):
        # Later manual edits must not make this look like a new receipt.
        report['initial_collection']={k:j['collection'][k] for k in
            ('status','reason','added','updated','unchanged','protected','skipped') if k in j['collection']}
    (folder/'calibration.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),'utf8')
    make_page(folder,report)
def compare(data):
    # Agreement with host/human decisions, not measured ground truth.
    stats=dict(effect_count=0,total=len(data['rows']),unreviewed=0,checked=0,uncertain=0,boxed=0,user_edits=0,first_changed=0,
               matched=0,wrong_grade=0,missed=0,extra=0,ocr_disagreement=0,confusion={})
    for r in data['rows']:
        v=r['decision'];g=v['grade']
        if g=='UNREVIEWED' or (data.get('review_scope')=='focused' and not (r.get('verified') or r.get('human'))):
            stats['unreviewed']+=1
            continue
        stats['effect_count']+=int(bool(v.get('effect')))
        stats['user_edits']+=int(bool(r.get('human')))
        stats['boxed']+=int('box' in v)
        def normalized(grade):
            return grade if grade=='UNCERTAIN' or row_loss(r,grade) else 'NORMAL'
        if r['first']['grade']!='UNREVIEWED':stats['first_changed']+=int(normalized(r['first']['grade'])!=normalized(g))
        if g=='UNCERTAIN':
            stats['uncertain']+=1
            continue
        if not data.get('model_id'):continue
        stats['checked']+=1
        def score(z):
            return z['score']+.1*(z.get('ocr')==z['grade'] and z.get('ocr_score',0)>=.65)-.08*abs(z['frame']-2)
        best=max(r['model'],key=score,default={})
        pred=best.get('grade','NONE')
        if best.get('ocr') and best['ocr']!=pred:stats['ocr_disagreement']+=1
        target=g if row_loss(r,g) else 'NO_LOSS'
        candidate=pred if row_loss(r,pred) else 'NO_LOSS'
        line=stats['confusion'].setdefault(target,{})
        line[candidate]=line.get(candidate,0)+1
        key='matched' if target==candidate else 'missed' if candidate=='NO_LOSS' else 'extra' if target=='NO_LOSS' else 'wrong_grade'
        stats[key]+=1
    return stats

def make_page(folder,data):
    data['metrics']=compare(data)
    (folder/'comparison.json').write_text(json.dumps(data['metrics'],ensure_ascii=False,indent=2),'utf8')
    page=(Path(__file__).parent/'audit.html').read_text('utf8')
    (folder/'audit.html').write_text(page.replace('/*REPORT*/null',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')),'utf8')
