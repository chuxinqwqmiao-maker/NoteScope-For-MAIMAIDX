# SPDX-License-Identifier: MIT
"""Local, read-only comparison against a previous NoteScope independent test."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BUNDLE = '3a543fd150cbbd91f950645bd6e82c4fbee62e853cfae40adbb7e21a9f67964f'
STATES = {
    'not_needed': '原记录未达到双画面补查条件',
    'unavailable': '第二路检查不可用，请检查帧率、布局和模型',
    'uncertain_geometry': '未确认实体圆屏的位置，不能可靠定位按键',
    'unverified_sync': '两路同步性未通过检查，未合并判定',
    'no_bezel': '实体按键灯取样不可用',
    'secondary_error': '实体手元读取失败，保留原结果',
    'complete': '两路同步通过，已复查实体手元',
}
AUX = {
    'complete': '已检查',
    'no_pending': '无待核',
    'skipped': '工程、模型或视频未通过检查',
    'base_mismatch': '基础模型不匹配',
    'model_mismatch': '辅助模型不匹配',
    'disabled': '已停用',
    'inactive': '本机未启用',
}


class Stop(Exception):
    """Only constant, non-identifying messages may be shown to the player."""


def choose(folder, video):
    if folder and video:
        return Path(folder), Path(video)
    import tkinter as tk
    from tkinter import filedialog as dialog
    root = tk.Tk()
    root.withdraw()
    try:
        if not folder:
            selected = dialog.askopenfilename(parent=root, title='选原工程里的 inference.json',
                                               filetypes=[('NoteScope', 'inference.json')])
            if not selected:
                raise Stop('已取消，未更改工程。')
            folder = Path(selected).parent
        if not video:
            video = dialog.askopenfilename(parent=root, title='选最初送去分析的原视频，别选导出的复盘',
                                            filetypes=[('手元', '*.mp4 *.mkv *.mov *.m4v *.avi *.webm')])
            if not video:
                raise Stop('已取消，未更改工程。')
        return Path(folder), Path(video)
    finally:
        root.destroy()


def local(path):
    return not str(path).startswith(('\\\\', '//')) and not path.is_symlink() and not str(path.resolve()).startswith(('\\\\', '//'))


def original(folder, video):
    import r61_review as aux
    import core
    if not local(video) or not video.is_file() or not local(folder):
        raise Stop('请选择原视频和工程所在的本机目录。')
    for name in ('review.notescope.json', 'inference.json'):
        path = folder / name
        if not local(path) or not path.is_file() or not 0 < path.stat().st_size <= 64*1024*1024:
            raise Stop('需同一原工程的 review.notescope.json 和 inference.json。只有网页或单个 JSON 时可用随包检查页。')
    try:
        _, p, raw = aux.read_project(video,folder)
        if p['scene'] != 'dual':
            raise Stop('这份工程没有双画面记录，不能把单路画面当成两路。')
        m = core.probe(str(video))
        if abs(p['duration']-m['duration']) > .001 or raw['window'][1] > m['duration']+.001:
            raise ValueError
        view = {k:p.get(k) for k in ('capture','ring','quad','scene','cabinet')}
        x,y,w,h = core.box(view['capture'])
        a,b,c,d = core.box(view['ring'])
        overlap = max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
        if overlap>.08*min(w*h,c*d):
            raise ValueError
        quad = view['quad']
        if quad is not None and (len(quad)!=8 or not all(type(v) in (int,float) and -.3<=v<=1.3 for v in quad)):
            raise ValueError
        if not 15<=float(Fraction(m['fps']))<=120:
            raise Stop('原视频帧率不满足双画面复查条件。')
        if p['model_review'].get('centers'):
            raise Stop('原工程用了自定义按键中心，不能直接套到另一机位。')
        return m,p,raw,view
    except Stop:
        raise
    except Exception as exc:
        raise Stop('原片、工程、谱面和推理记录未通过配对检查。请选同一次导出的两份 JSON 和未转码的原片。') from exc


def verified_weights(folder,raw):
    import r61_review as aux
    def digest(path, bound):
        if not local(path) or not 0<path.stat().st_size<=bound:
            raise ValueError
        return sha256(path.read_bytes()).hexdigest()
    judge = folder/'judge.onnx'
    if not local(folder) or not local(judge) or not judge.is_file():
        raise Stop('未找到已启用的公开模型。可把完整公开包的 models 文件夹放在检查工具旁，或用 --models 指定。')
    try:
        manifest = folder/'judge.bundle.json'
        if not local(manifest) or manifest.stat().st_size>16384:
            raise ValueError
        d = json.loads(manifest.read_text('utf-8-sig'))
        blob = json.dumps(d,sort_keys=True,separators=(',',':')).encode()
        if sha256(blob).hexdigest()!=BUNDLE or digest(judge,12000000)!=aux.JUDGE_SHA:
            raise ValueError
        for name,h in d.items():
            if name not in ('schema','judge') and (raw['temporal_models'][name]['sha256']!=h
                    or digest(folder/('judge.'+name+'.onnx'),3000000)!=h):
                raise ValueError
    except Exception as exc:
        raise Stop('公开权重和原工程使用的模型不一致，未执行第二路推理。') from exc
    return judge.resolve()


def restore(m,p,raw,view):
    import model_review as mr
    lo,hi = raw['window']
    options = dict(start=lo,seconds=hi-lo)
    rows = mr.make_rows(m,p,view,options)
    j = dict(m=m,rows=rows,final={},signals={},area=view['capture'],window=(lo,hi),
             scene='dual',temporal_models={},sampling={},pending=set(),marks={})
    entries = {item['noteId']:item for item in raw['rows']}
    if len(rows)!=len(entries):
        raise Stop('原工程与复查范围不符。')
    for row in rows:
        i = row['i']
        item = entries[i]
        if (row['kind']!=item['kind'] or row['label']!=item['position']
                or not math.isclose(row['q'],item['q'],abs_tol=1.1e-5,rel_tol=0)):
            raise Stop('无法匹配原谱面的时间或键位。')
        row.update(sequence_trace=item.get('sequence') or {},sample_times=item['times'])
        j['signals'][i] = item['detections']
        j['final'][i] = item['decision']
    return j,options


def compare(folder, video, models, quick):
    import dual_review as dual
    import model_review as mr
    import neural
    import r61_review as aux
    import tail_feedback
    m,p,raw,view = original(folder,video)
    j,options = restore(m,p,raw,view)
    keys = [r for r in j['rows'] if dual.key(r)]
    blank = sum(j['final'][r['i']]['grade']=='UNCERTAIN' and dual._blank(r) for r in keys)
    # The earlier engine never tried to read a printed TOO LATE on the primary
    # view. Recheck even a single eligible tail before considering the second view.
    tails = {r['i'] for r in j['rows'] if tail_feedback.eligible(r)
             and j['final'][r['i']]['grade']=='UNCERTAIN'}
    total = len(j['rows'])
    old = sum(v['grade']!='UNCERTAIN' for v in j['final'].values())
    if old!=raw['recognized'] or old!=p['model_review']['recognized']:
        raise Stop('工程、明细和单颗记录计数不符，已停止。')
    lines = [
        'NoteScope · 双画面复查 · 本机只读',
        f'原记录已判 {old} / {total} 颗（{100*old/total:.2f}%），待核 {total-old} 颗',
        f'数字键位中，未读到判定字且仍待核 {blank} / {len(keys)} 颗',
        f'可复查的待核星星尾 {len(tails)} 颗',
    ]
    if not tails and (blank<20 or blank*2<len(keys)):
        return lines+[STATES['not_needed']+'。未启动第二次推理。']
    if dual.timeline.cv2 is None:
        raise Stop('缺少 OpenCV，无法定位两路画面。请使用装好 NoteScope 依赖的 Python。')
    info = {}
    judge = None
    if not quick:
        try:
            judge = verified_weights(models,raw)
        except Stop as exc:
            lines.append(str(exc))
    if not judge:
        print('正在检查两个圆屏的位置和同步性，不加载权重。',flush=True)
        if dual.alignment(j,view,mr,info):
            lines.append('三个时段的画面同步检查通过，本次未运行第二路判定。')
    else:
        print('正在用 CPU 重查主画面，随后按同步检查结果复查手元。请保持窗口打开。',flush=True)
        # Compare fresh local decisions with the original. Do not use imported
        # decisions as new model output or write anything back into the project.
        original_grades = {i:v['grade'] for i,v in j['final'].items()}
        j.update(id='diagnostic',rows=mr.make_rows(m,p,view,options),final={},signals={})
        neural.run(j,dict(options,judge_model=str(judge)),project=p,view=view)
        current = j['sampling']
        info = current['dual_review']
        lines.append(f"主画面追加文字检查 {current.get('word_probes',0)} 颗，通过 {current.get('word_confirmed',0)} 颗")
    for n,item in enumerate(info.get('checks',[]),1):
        text = '通过' if item['matched'] else '未通过'
        if 'lag_ms' in item:
            text += f" · 估计时差 {item['lag_ms']:.1f} ms · 同步相关度 {item['score']:.3f}"
        else:
            text += ' · 有效动态或帧数不足'
        lines.append(f'时段 {n}　'+text)
    state = info.get('state')
    if state:
        lines.append(STATES.get(state,'未能完成复查'))
    if judge:
        new = sum(v['grade']!='UNCERTAIN' for v in j['final'].values())
        added = sum(original_grades[i]=='UNCERTAIN' and v['grade']!='UNCERTAIN' for i,v in j['final'].items())
        lost = sum(original_grades[i]!='UNCERTAIN' and v['grade']=='UNCERTAIN' for i,v in j['final'].items())
        lines.append(f'原待核中新判 {added} 颗，转回待核 {lost} 颗，复查已判 {new} / {total} 颗（{100*new/total:.2f}%），仍待核 {total-new} 颗')
        if tails:
            resolved = sum(j['final'][i]['grade']!='UNCERTAIN' for i in tails)
            lines.append(f'原待核星星尾中，新判 {resolved} 颗，仍待核 {len(tails)-resolved} 颗')
    if state=='complete':
        fb = info['sampling']
        if fb.get('tails_only'):
            lines.append('第二路只检查了待核星星尾附近的画面')
        else:
            lines.append('第二路实体按键灯已取样' if fb.get('bezel') else '无实体按键灯取样')
            lines.append('第二路多数按键未读到判定字' if fb.get('hidden_letters') else '第二路未触发大面积缺字提示')
        lines.append(f"第二路补充判定 {info['recovered']} 颗")
        kinds = Counter(v.get('source') for v in j['final'].values() if v.get('view')=='handcam')
        labels = dict(sequence='连续帧文字',feedback='按键反馈',contact='接触反馈',motion='动作反馈',
                      impact='击打时序',rim='外圈反馈',native='原帧文字',word_track='多帧文字框与字形',
                      strip='星星尾判定条')
        if info['recovered']:
            lines.append('补充来源　'+'、'.join(f'{name} {kinds[k]}' for k,name in labels.items() if kinds[k]))
    if judge:
        extra = aux.status()
        if extra['state']=='enabled':
            print('正在单独核对原记录的 R6.1 建议，结果不参与上述覆盖率。',flush=True)
            extra = aux.assist(video,folder,p) or extra
        if extra['state']=='complete':
            lines.append(f"R6.1 单独检查原待核 {extra['examined']} 颗，提供 {extra['suggestions']} 条参考，未改判")
        else:
            lines.append('R6.1 '+AUX.get(extra['state'],'本次未启动'))
    lines.append('覆盖率只统计判定数量。未检出不代表没有掉分。未修改工程、视频或训练库。')
    return lines


def main():
    args = argparse.ArgumentParser(description='NoteScope 本地双画面检查')
    args.add_argument('--folder',help='原工程所在文件夹')
    args.add_argument('--video',help='原视频文件')
    args.add_argument('--models',type=Path,help='公开版 models 文件夹')
    args.add_argument('--quick',action='store_true',help='只检查取景和同步性')
    args.add_argument('--no-save',action='store_true',help='只在终端显示检查摘要')
    opt = args.parse_args()
    engine = HERE/'engine'
    if not (engine/'dual_review.py').is_file():
        raise Stop('请先完整解压检查包。')
    if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):
        raise Stop('未找到 FFmpeg 或 ffprobe，请使用原先可以运行 NoteScope 的环境。')
    folder,video = choose(opt.folder,opt.video)
    sys.path.insert(0,str(engine))
    import notescope_paths
    models = opt.models or (HERE/'models' if (HERE/'models').is_dir() else
                            Path(os.environ.get('NOTESCOPE_JUDGE_MODEL') or notescope_paths.judge_model()).parent)
    os.environ.update(NOTESCOPE_DEVICE='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                      MKL_NUM_THREADS='1',NOTESCOPE_STATIC='',OPENCV_FOR_THREADS_NUM='2')
    # No uploads, remote searches, client state, task resumption or database reads.
    def offline(action, args):
        if action in ('socket.connect','socket.getaddrinfo','socket.sendto'):
            raise Stop('检查包不发起网络请求。')
    sys.addaudithook(offline)
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix='notescope-check-') as tmp:
        for key in ('NOTESCOPE_HOME','NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_JUDGE_MODEL',
                    'NOTESCOPE_DX_MODEL','NOTESCOPE_CHARTS','DSH_HOME','CODEX_HOME'):
            os.environ[key]=str(Path(tmp)/key.lower())
        report = '\n'.join(compare(folder,video,models,opt.quick))+'\n'
    print('\n'+report,flush=True)
    if not opt.no_save:
        dest = HERE/('NoteScope-Check-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.txt')
        try:
            with dest.open('x',encoding='utf-8-sig') as fp:
                fp.write(report)
            print('可转发的摘要已保存在检查工具旁的 '+dest.name)
        except OSError:
            print('检查目录不可写，可直接复制上面的摘要。')


if __name__=='__main__':
    try:
        main()
    except Stop as exc:
        print(exc)
        sys.exit(2)
    except KeyboardInterrupt:
        print('已取消。没有修改原工程。')
        sys.exit(130)
    except ImportError:
        print('缺少 Python 依赖。请用已安装 Pillow、NumPy、OpenCV 和 ONNX Runtime 的 Python。')
        sys.exit(3)
    except Exception:
        print('本机检查未能完成。请确认包已完整解压、工程未经编辑，并使用原先可正常分析的 Python、FFmpeg 和原片。')
        sys.exit(4)
