// Per-export recap. The only unit for loss is achievement percentage points.
// Pending and unpriced events never get an invented value, even in the poster.
function createRecap(data, video, renderRows, playMark, clearMark) {
  const $ = selector => document.querySelector(selector);
  const {duration, start, counts} = data.timeline;
  document.title = data.fileStem;
  const palette = {PERFECT:'#f09622', GREAT:'#f34299', GOOD:'#1bb787', MISS:'#8b8fa7'};
  const eps = 1e-10;
  const element = (tag, cls, label) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (label !== undefined) node.textContent = label;
    return node;
  };
  const sparse = data.review?.mode === 'test' && data.review.low_coverage;
  const round = n => n.toFixed(4);
  const loss = r => {
    if (sparse && !r.drops) return r.pending ? '待核，损失未知' : '未检出';
    if (r.unknown && !r.hi) return '扣分未知';
    const spread = r.hi - r.lo > eps ? '–' + round(r.hi) + '%' : '';
    return round(r.lo) + '%' + spread + (r.unknown ? ' + 未知' : '');
  };
  const clock = n => {
    const s = Math.floor(n + 1e-7);
    return String(Math.floor(s / 60)).padStart(2,'0') + ':' + String(s % 60).padStart(2,'0');
  };
  const span = b => clock(b.a) + '–' + clock(Math.ceil(b.b - 1e-7));
  const valueText = r => grades.has('待核') ? '待核不扣分' : loss(r);
  const share = n => (100 * n).toFixed(1) + '%';
  const titleFor = b => b.cfg ? b.cfg : span(b);
  function sum(events) {
    const out = {events, lo:0, hi:0, drops:0, pending:0, unknown:0, fast:0, late:0,
                 layers:{PERFECT:0, GREAT:0, GOOD:0, MISS:0}};
    const groups = new Map();
    for (const e of events) {
      if (e.pending) { out.pending++; continue; }
      out.drops++;
      if (e.dir === 'FAST') out.fast++;
      if (e.dir === 'LATE') out.late++;
      if (!e.bounds) { out.unknown++; continue; }
      const [low, high] = e.bounds;
      out.lo += low;
      out.hi += high;
      out.layers[e.grade] += low;
      if (e.pool) {
        const [key, size, p2] = e.pool;
        if (!groups.has(key)) groups.set(key, {size, p2, width:high - low, seen:0});
        groups.get(key).seen++;
      }
    }
    for (const {size, p2, width, seen} of groups.values()) {
      // Tight bounds for just these members of a known BREAK group.
      const extra = Math.max(0, p2 - (size - seen)) * width;
      out.lo += extra;
      out.layers.PERFECT += extra;
      out.hi -= Math.max(0, seen - p2) * width;
    }
    if (Math.abs(out.hi - out.lo) < eps) out.hi = out.lo;
    return out;
  }
  function byLoss(a,b) { return b.lo - a.lo || b.hi - a.hi || b.drops - a.drops; }
  function topConfig(b) {
    const groups = new Map();
    for (const e of b.events) {
      if (e.pending || !e.note) continue;
      if (!groups.has(e.cfg)) groups.set(e.cfg, []);
      groups.get(e.cfg).push(e);
    }
    const peak = Array.from(groups, ([cfg,list])=>({...sum(list),cfg})).sort(byLoss)[0];
    return peak ? peak.cfg + ' ' + peak.drops + ' 颗' : '';
  }
  const grades = new Set();
  const names = {PERFECT:'绝赞落',GREAT:'GREAT',GOOD:'GOOD',MISS:'MISS','待核':'待核','绝赞':'绝赞'};
  const gradeName = () => grades.size ? [...grades].map(g=>names[g]).join(' + ') : '全部判定';
  const includeType = m => !$('#kind').value || $('#kind').value === m.nt;
  const includeGrade = m => !grades.size || (m.pending ? grades.has('待核') :
    grades.has('绝赞') ? m.nt === 'BREAK' : grades.has(m.grade));
  const modeName = () => [$('#kind').value,gradeName()].filter(Boolean).join(' · ');
  const title = () => grades.has('待核') ? '待核记录' : modeName();
  let marks, total, configs, weak, local;
  function localPractice() {
    local = configs.filter(b=>b.seen<12 && b.drops>=3).map(b=>{
      const spot=practiceSpot(b);
      return {b,spot};
    }).filter(p=>p.spot.drops>=3).sort((a,b)=>byLoss(a.spot,b.spot))[0];
    const host=$('#short-run');
    host.replaceChildren();
    if (!local) {host.hidden=true;return;}
    const {b,spot} = local;
    const action=element('button','',span(spot)+' · '+b.cfg+' · '+spot.drops+' 颗掉分 · 损失 '+loss(spot));
    action.dataset.mark=b.cfg;
    action.onclick=()=>pick(b);
    host.append(element('strong','','局部练习'),action,element('small','','该配置样本少，单独提示。'));
    host.hidden=false;
  }
  function applyFilters() {
    const relevant = data.events.filter(includeType);
    marks = relevant.filter(includeGrade);
    total = sum(marks);
    configs = [];
    const kind = $('#kind').value;
    for (const [cfg, all] of Object.entries(counts)) {
      const exposure = data.timeline.exposure[cfg];
      const scope = grades.has('绝赞') ? 'BREAK' : kind;
      if (grades.has('绝赞') && kind && kind !== 'BREAK') continue;
      const count = scope ? exposure[scope] || 0 : all;
      if (!count) continue;
      const stats = sum(marks.filter(m=>m.cfg === cfg));
      const excluded = relevant.filter(m=>m.cfg===cfg && m.pending && (!scope || m.nt===scope)).length;
      const seen = Math.max(0, count - excluded);
      configs.push({...stats, cfg, count, excluded, seen, ratio:seen ? stats.drops / seen : 0});
    }
    weak = configs.filter(x=>x.seen >= 12 && x.drops >= 3)
      .sort((a,b)=>b.ratio-a.ratio || byLoss(a,b)).slice(0,3);
    for (const btn of document.querySelectorAll('#grade-tabs button')) {
      const key=btn.dataset.grade;
      btn.setAttribute('aria-pressed',String(key ? grades.has(key) : grades.size === 0));
    }
    $('#filter').value = grades.size > 1 ? 'multi' : [...grades][0] || '';
    $('#grade-stats').textContent = title() + ' · ' + (grades.has('待核') ?
      total.pending + ' 颗待核' : (sparse?'检出 ':'') + total.drops + ' 颗掉分');
  }
  function updateTable() {
    const byGrade = data.events.filter(m=>includeGrade(m) && inZone(m,zone) && (!cfg || m.cfg === cfg));
    for (const tr of $('#stats').children) {
      const kind = tr.dataset.kind;
      const subset = byGrade.filter(m=>m.nt === kind);
      const row = sum(subset);
      const count = g => subset.filter(m=>!m.pending && m.grade === g).length;
      const columns = [row.drops,kind === 'BREAK' ? count('PERFECT') : '—',
        count('GREAT'),count('GOOD'),count('MISS'),row.pending,loss(row)];
      columns.forEach((v,i)=>tr.children[i+1].textContent=v);
      tr.classList.toggle('chosen', $('#kind').value===kind);
    }
    const picked = sum(marks.filter(matches));
    const detail = current() ? ' · '+current() : '';
    $('#sum').textContent=(data.review?.mode==='test'?'ONNX 独立测试 · 识别 '+data.review.recognized+' / '+data.review.total+' 颗 · ':'') +
      title()+detail+(sparse?' · 检出掉分 ':' · 掉分 ')+picked.drops+' 颗，待核 '+picked.pending+' 颗。点表格切换音符类型。';
  }
  function refresh() {
    cfg = ''; zone = null;
    clearMark();
    build();
    renderRows();
  }
  for (const btn of document.querySelectorAll('#grade-tabs button')) {
    btn.onclick = () => {
      const key = btn.dataset.grade;
      if (!key) grades.clear();
      else if (key==='待核') {
        const old=grades.has(key); grades.clear(); if (!old) grades.add(key);
      } else {
        grades.delete('待核'); grades.delete('绝赞');
        if (grades.has(key)) grades.delete(key); else grades.add(key);
      }
      refresh();
    };
  }
  function setGrade() {
    const key = $('#filter').value;
    if (key === 'multi') return;
    grades.clear();
    if (key) grades.add(key);
    if (key === '绝赞') $('#kind').value = '';
    refresh();
  }
  function setKind() {
    if (grades.has('绝赞')) grades.clear();
    refresh();
  }
  const warn = data.review?.score_check;
  const test = data.review?.mode === 'test';
  const mismatch = warn?.status === 'mismatch' && Number.isFinite(warn.actual) &&
    Array.isArray(warn.predicted) && warn.predicted.length === 2 && warn.predicted.every(Number.isFinite) ?
    Math.max(0, warn.predicted[0]-warn.actual,warn.actual-warn.predicted[1]) : 0;
  const status = test ? '模型独立测试 · 未核分' :
    warn?.status === 'within_range' ? (warn.whole_chart === false ? '片段核分相符' : '总分相符') :
    warn?.status === 'mismatch' ? (mismatch ? '尚差 ' + round(mismatch) + '%' : '核分存在差异') : '总分未核实';

  let cfg = '', zone = null, bins = [], top = [], step, maximum;
  function practiceSpot(b) {
    const parts = bins.map(bin => ({
      a:bin.a, b:bin.b, ...sum(bin.events.filter(m=>m.cfg === b.cfg))
    }));
    return parts.filter(z=>z.drops).sort((a,b)=>b.drops-a.drops || byLoss(a,b))[0];
  }
  function advice() {
    if (!weak.length) return local ? '回看 '+span(local.spot)+' 的「'+local.b.cfg+'」，有 '+local.spot.drops+' 颗掉分。样本较少，仅提示这一段。' : '';
    const best = weak[0], spot = practiceSpot(best);
    const direction = spot.fast + spot.late;
    let timing = '';
    if (direction >= 3 && Math.max(spot.fast,spot.late)/direction >= .75)
      timing = spot.fast > spot.late ? '有快慢标记的掉分以 FAST 为主，留意抢拍。' : '有快慢标记的掉分以 LATE 为主，留意拖拍。';
    return '先练「'+best.cfg+'」，回看 '+span(spot)+' 的 '+spot.drops+' 颗掉分。'+timing;
  }
  const inZone = (m,b) => !b || (m.t >= b.a && m.t < b.b);
  const matches = m => includeType(m) && includeGrade(m) && (!cfg || m.cfg === cfg) && inZone(m, zone);
  const current = () => zone ? span(zone) : cfg;
  function cue(t) {
    if (video.readyState) {
      video.currentTime = Math.min(t, video.duration || t);
      video.play().catch(()=>{});
    }
  }
  function tick() {
    const t = Math.max(0, Math.min(video.currentTime || 0, duration));
    $('#seek').value = t;
    $('#seek').setAttribute('aria-valuetext', clock(t));
    $('#cursor').style.left = (100 * t / duration) + '%';
  }
  function mask() {
    const name = current();
    $('#mask').hidden = !name;
    $('#mask-name').textContent = name;
    document.querySelectorAll('[data-mark]').forEach(button => {
      const active = button.dataset.mark === name;
      button.classList.toggle('on', active);
      button.setAttribute('aria-pressed', String(active));
    });
    document.querySelectorAll('#bars .bucket').forEach((btn,i) => {
      const active = zone === bins[i] || (!!cfg && bins[i].events.some(m=>m.cfg === cfg));
      btn.classList.toggle('on',active);
      btn.setAttribute('aria-pressed',String(active));
    });
    updateTable();
    const p = $('#picked');
    p.replaceChildren();
    if (!name) {
      p.textContent = '点柱子回看对应片段，点下方配置筛选判定。拖动紫色进度条可以精确定位。';
      return;
    }
    const list = marks.filter(matches);
    const r = sum(list);
    const first = element('b', '', name + ' · ' + r.drops + ' 颗掉分 · ' + valueText(r));
    p.append(first, '　待核 ' + r.pending);
    const clear = element('button','','清除筛选');
    clear.onclick = reset;
    p.append(clear);
  }
  function reset() {
    cfg = '';
    zone = null;
    mask();
    renderRows();
  }
  function pick(b) {
    if (b === zone || (b.cfg && b.cfg === cfg)) { reset(); return; }
    cfg = b.cfg || '';
    zone = b.cfg ? null : b;
    const focus = b.cfg && b.drops ? practiceSpot(b) : b;
    const mark = focus.events.find(m=>!m.pending) || focus.events[0];
    if (mark) playMark(mark);
    else {
      clearMark();
      if (zone) cue(zone.a);
    }
    mask();
    renderRows();
    $('#rows').scrollTop = 0;
    if (video.getBoundingClientRect().bottom < 80 && (mark || zone)) video.scrollIntoView({block:'center'});
  }
  $('#reset-list').onclick = reset;
  const seek = $('#seek');
  seek.max = duration;
  seek.oninput = () => {
    if (video.readyState) video.currentTime = Number(seek.value);
    tick();
  };
  for (const event of ['timeupdate','seeked','loadedmetadata','play','ended']) video.addEventListener(event,tick);

  function bucket(b) {
    const btn = element('button','bucket');
    btn.style.flexBasis = (100 * (b.b-b.a) / duration) + '%';
    const sub = topConfig(b);
    const label = [span(b) + '　' + valueText(b),
      b.drops + ' 颗掉分 · ' + b.pending + ' 颗待核', sub && '主要配置　' + sub].filter(Boolean).join('\n');
    btn.setAttribute('aria-label',label);
    if (b.pending) btn.dataset.pending = b.pending;
    for (const [key,n] of Object.entries({...b.layers, range:b.hi-b.lo})) {
      if (n <= eps) continue;
      const segment = element('i',key);
      if (palette[key]) segment.style.backgroundColor = palette[key];
      segment.style.height = 100 * n / maximum + '%';
      btn.append(segment);
    }
    btn.onclick = () => pick(b);
    const tip = $('#hint-bar');
    btn.onpointerenter = btn.onfocus = () => {
      tip.textContent = label;
      tip.hidden = false;
      const pad = tip.offsetWidth / 2;
      const x = btn.offsetLeft + btn.offsetWidth / 2;
      tip.style.left = Math.max(pad, Math.min($('#bars').clientWidth-pad,x)) + 'px';
    };
    btn.onpointerup = btn.onpointerleave = btn.onblur = () => { tip.hidden = true; };
    btn.onkeydown = e => {
      const sibling = e.key === 'ArrowLeft' ? btn.previousElementSibling :
        e.key === 'ArrowRight' ? btn.nextElementSibling : null;
      if (sibling) {e.preventDefault(); sibling.focus();}
      if (e.key === 'Escape') tip.hidden = true;
    };
    return btn;
  }
  function choice(b, peak, all=false) {
    const btn = element('button','pick');
    const title = titleFor(b);
    btn.dataset.mark = title;
    const row = element('span','line-cfg');
    const ratio = b.seen ? share(b.ratio) : '未核';
    const headline = b.cfg && !all ? '掉分占比 ' + ratio : valueText(b);
    row.append(element('strong','',title), element('b','',headline));
    const bar = element('span','meter');
    const value = element('i');
    value.style.width = (peak ? 100 * (b.cfg && !all ? b.ratio : b.lo) / peak : 0) + '%';
    bar.append(value);
    const extra = b.cfg ? b.drops + ' / ' + b.seen + ' 颗掉分 · ' +
      (all ? ratio + ' · 待核 ' + b.excluded : '损失 ' + loss(b)) :
      [b.drops + ' 颗掉分', topConfig(b), b.pending && '待核 ' + b.pending].filter(Boolean).join(' · ');
    btn.append(row,bar,element('small','',extra));
    const example = b.events.find(m=>!m.pending) || b.events[0];
    if (b.cfg && !all && example?.why) {
      const spot = practiceSpot(b);
      const clue = spot?.events.find(m=>!m.pending) || example;
      btn.append(element('small','reason',span(spot)+' · '+clue.why));
    }
    btn.onclick = () => pick(b);
    return btn;
  }
  function build() {
    applyFilters();
    step = Number($('#window').value);
    // Normal tracks use the requested size. Memory stays bounded on long files.
    if (duration > step * 480) step = Math.ceil(duration / 480);
    const raw = Array.from({length:Math.ceil(duration/step)}, ()=>[]);
    for (const m of marks) raw[Math.min(raw.length-1, Math.floor(m.t/step))].push(m);
    bins = raw.map((events,i) => ({a:i*step,b:Math.min((i+1)*step,duration),...sum(events)}));
    top = bins.filter(b=>b.lo > eps).sort(byLoss).slice(0,3);
    maximum = Math.max(...bins.map(b=>b.hi)) || 1;
    $('#axis-max').textContent = total.hi ? '最高柱 ' + round(maximum) + '%' : '暂无可计损失';
    $('#loss-value').textContent = valueText(total);
    $('#bars').replaceChildren(...bins.map(bucket));
    $('#hint-bar').hidden = true;
    const tickCount = Math.max(1,Math.min(4,Math.floor(duration)));
    $('#ticks').replaceChildren(...Array.from({length:tickCount+1},(_,i)=>element('span','',clock(duration*i/tickCount))));
    $('#hot-intro').textContent = '每 ' + step + ' 秒一段，按已知损失下限排序';
    $('#weak-intro').textContent = '掉分颗数 ÷ 非待核颗数，至少 12 颗且掉分 ≥ 3 颗';
    $('#hot').replaceChildren(...top.map(b=>choice(b,top[0].lo)));
    $('#weak').replaceChildren(...weak.map(b=>choice(b,1)));
    if (!top.length) $('#hot').textContent = total.unknown || sparse ? '扣分数值未知，未列出集中段。' : '没有可计的掉分。';
    if (!weak.length) $('#weak').textContent = '没有配置达到样本门槛，暂不判断薄弱项。';
    const ordered = configs.slice().sort(byLoss);
    $('#all-cfg').replaceChildren(...ordered.map(b=>choice(b,ordered[0].lo,true)));
    if (!configs.length) $('#all-cfg').textContent = '当前范围没有可对应的配置。';
    localPractice();
    const note = advice();
    $('#lens').textContent = [status + '。', total.unknown ? '有 '+total.unknown+' 颗缺少扣分依据。' : '',
      '本局待核 ' + data.stats.pending + ' 颗另列。', note].join('');
    zone = null;
    mask();
    tick();
    poster();
  }
  $('#window').onchange = () => {build(); renderRows();};

  // Draw directly at export resolution. No screenshots, remote fonts or file URLs.
  function poster() {
    const cv = $('#poster');
    const extra = data.gauge?.board?.missing && !grades.size && !$('#kind').value;
    if(cv.height!==(extra?1510:1210))cv.height=extra?1510:1210;
    const c = cv.getContext('2d');
    if (!c) { $('#save').disabled = true; return; }
    const ink = '#241654', muted = '#625985', pink = '#b5226b', purple = '#6852ce', white = '#ffffff';
    const box = (x,y,w,h,r,fill) => {
      c.fillStyle = fill;
      c.beginPath();
      if (c.roundRect) c.roundRect(x,y,w,h,r);
      else c.rect(x,y,w,h);
      c.fill();
    };
    function text(s,x,y,size,color=ink,bold=true,align='left',width=1480) {
      c.fillStyle = color;
      c.textAlign = align;
      c.font = (bold ? '700 ' : '400 ') + size + 'px Torus,RoundCN,"Microsoft YaHei",system-ui,sans-serif';
      c.fillText(String(s),x,y,width);
    }
    const dot = (x,y,r,fill) => {
      c.fillStyle=fill; c.beginPath(); c.arc(x,y,r,0,Math.PI*2); c.fill();
    };
    function art(key,x,y,w,h) {
      const img=assets[key];
      if(img?.complete && img.naturalWidth) c.drawImage(img,x,y,w,h);
    }
    const jacket=!!assets.jacket;
    const fade = c.createLinearGradient(0,0,1680,cv.height);
    fade.addColorStop(0,'#fce5f3'); fade.addColorStop(1,'#e4dffc');
    box(0,0,1680,cv.height,0,fade);
    if (assets.back) {
      c.globalAlpha=.15;
      art('back',0,-200,1680,1920);
      c.globalAlpha=1;
    }
    box(0,0,1680,179,0,ink);
    if (assets.back) {
      c.globalAlpha=.12;
      art('back',0,-250,1680,1920);
      c.globalAlpha=1;
      art('band',0,174,1680,6);
    }
    if (jacket){
      box(31,19,141,141,9,white);
      art('jacket',36,24,131,131);
    }
    c.save();
    if (jacket)c.translate(145,0);
    dot(79,55,24,'#28d6df'); dot(79,55,17,ink); dot(79,55,10,'#ff59a6');
    text('NoteScope   /   手元复盘',123,66,31,white);
    c.restore();
    const mirror = data.mirrorBadge;
    const modeX = jacket ? 686 : 561;
    text(modeName(),modeX,mirror?40:65,26,'#96f2f0',true,'left',jacket?435:585);
    if (mirror) {
      box(modeX,51,206,36,11,mirror.fill);
      text(mirror.label,modeX+103,77,22,mirror.ink,true,'center',190);
    }
    text(data.title,jacket?197:56,137,49,white,true,'left',jacket?625:770);
    text(status,1620,65,27,'#ffdf76',true,'right',475);
    const headings = [['谱面类型',chartKind,910,110], [chart.level_value?'难度 · 定数':'难度 · 等级',chartRank+' '+chartValue,1115,268],
      ['谱面 ID',String(chartNumber),1345,140],['NOTE 数',noteText,1532,188]];
    for (const [name,value,x,bound] of headings) {
      text(name,x,109,19,'#ccbfec',true,'center',bound);
      if(name==='谱面类型' && assets.family){
        art('family',x-51,117,102,38);
      } else text(value,x,146,27,white,true,'center',bound);
    }
    const h = data.hud || {};
    const result = Number.isFinite(h.achievement) ? h.achievement.toFixed(4)+'%' : '—';
    const metrics = [
      sparse ? ['判定覆盖率，达成率未知', (data.review.coverage*100).toFixed(1)+'%', ink] : ['Achievement', result, ink],
      [grades.size || $('#kind').value ? '所选达成率损失' : '达成率损失',valueText(total),pink],
      ['记录到的掉分',total.drops + ' 颗',ink],
      ['本局待核 · 另列',data.stats.pending + ' 颗',purple]
    ];
    metrics.forEach(([name,value,col],i)=>{
      const x=56+i*396;
      box(x,205,380,118,20,white);
      text(name,x+24,246,22,muted);
      text(value,x+24,297,38,col,true,'left',331);
    });
    box(56,346,1568,320,25,white);
    if (assets.title) {
      art('title',72,357,207,57);
      text('分段损失',175,396,27,ink,true,'center',133);
    } else text('分段损失',85,399,32);
    text('每 '+step+' 秒一柱',assets.title?294:253,398,22,muted);
    const keys = [['绝赞落',palette.PERFECT],['GREAT',palette.GREAT],['GOOD',palette.GOOD],['MISS',palette.MISS],['区间上限','#aa9ada'],['待核','#7359bb']];
    keys.forEach(([name,col],i)=>{
      const x=690+i*155;
      const mask = ['PERFECT','GREAT','GOOD','MISS',null,'待核'][i];
      c.globalAlpha = mask && grades.size && !grades.has(mask) && !grades.has('绝赞') ? .38 : 1;
      if (i === 5) dot(x+8,389,7,col); else box(x,379,20,20,4,col);
      text(name,x+29,398,21,muted); c.globalAlpha=1;
    });
    const left = 204, wide = 1374, bottom = 599, height = 155;
    for (let j=0;j<3;j++) {
      const y=bottom-j*height/2;
      box(left,y,wide,2,0,'#e6dffa');
      text(total.hi ? round(maximum*j/2)+'%' : j ? '' : '0',left-20,y+7,19,muted,false,'right',115);
    }
    for (const b of bins) {
      const x = left+wide*b.a/duration, w = wide*(b.b-b.a)/duration;
      let y = bottom;
      for (const [key,n] of Object.entries({...b.layers, range:b.hi-b.lo})) {
        if (n<=eps) continue;
        const block = n*height/maximum;
        y -= block;
        const bw = Math.min(70,w*.78), bx=x+(w-bw)/2;
        box(bx,y,bw,block,0,palette[key] || '#e7defb');
        if (key === 'range') {
          c.save(); c.beginPath(); c.rect(bx,y,bw,block); c.clip();
          c.strokeStyle = '#8c79c8'; c.lineWidth=3; c.beginPath();
          for (let z=bx-block;z<bx+bw;z+=9) {c.moveTo(z,y+block);c.lineTo(z+block,y);}
          c.stroke();c.restore();
        }
      }
      if (b.pending) dot(x+w/2,429,Math.min(w*.42,5), '#7359bb');
    }
    const tickN = Math.max(1,Math.min(6,Math.floor(duration)));
    for(let j=0;j<=tickN;j++) text(clock(duration*j/tickN),left+wide*j/tickN,639,20,muted,true,j===tickN?'right':j?'center':'left');
    for (const [i,title,note,values] of [
      [0,'掉分集中段','按每段达成率损失的下限排列',top],
      [1,'本局易错配置','按掉分颗数占比排列 · 非待核 ≥ 12 颗且掉分 ≥ 3 颗',weak]
    ]) {
      const x = 56+i*796;
      box(x,688,772,386,25,white);
      text(title,x+28,739,32);
      text(note,x+28,778,21,muted,false,'left',720);
      if (!values.length) text(sparse?'可用证据不足，暂不排名':i?'暂未达到配置分析门槛':'没有可计损失的片段',x+30,877,27,muted);
      values.forEach((b,j)=>{
        const y=827+j*85;
        box(x+28,y-27,42,36,9,i?'#eee9ff':'#ffe6f1');
        text('0'+(j+1),x+49,y,21,i?purple:pink,true,'center');
        text(titleFor(b),x+89,y,26,ink,true,'left',340);
        text(i?share(b.ratio):loss(b),x+740,y,29,i?purple:pink,true,'right',305);
        const line = i ? b.drops+' / '+b.seen+' 颗掉分    ·    损失 '+loss(b)+'    ·    FAST '+b.fast+'   LATE '+b.late :
          [b.drops+' 颗掉分', topConfig(b), '待核 '+b.pending+' 颗'].filter(Boolean).join('    ·    ');
        text(line,x+89,y+34,21,muted,false,'left',648);
        if (j < values.length-1) box(x+28,y+50,716,1,0,'#e8e2f7');
      });
    }
    const cueText = (local && weak.length ?
        '先练「'+weak[0].cfg+'」的 '+span(practiceSpot(weak[0]))+'。另看 '+span(local.spot)+' 的「'+local.b.cfg+'」，该段掉分 '+local.spot.drops+' 颗。'
        : advice()) || (top.length ? '先回看 '+span(top[0])+' 的集中掉分段。' : '可按时间回看判定原帧。');
    text(sparse ? '至少一半音符待核，仅列出已检出的掉分。请结合原片复查。' : total.drops ? cueText : total.pending ? '当前范围仍有待核项。' : '当前筛选没有匹配的掉分。',61,1129,28,ink,true,'left',1550);
    const offset = start > .001 ? '视频起点对应原片 '+clock(start)+'。' : '';
    const gross = total.unknown ? '有 '+total.unknown+' 颗缺少扣分依据。' : '';
    text(offset+gross+'实色表示已知损失下限，斜纹补到上限。仅统计本次检出的判定，待核项另列。',61,1175,22,muted,false,'left',1550);
    if(extra){
      const {board,visual,steps,estimate,pred,top}=data.gauge;
      const sign=n=>n>0?'+'+n:String(n);
      box(56,1205,1568,261,25,white);
      text('结算与画面核对',91,1258,32,ink);
      text('结算掉分 '+board.losses+' 颗   ·   画面 '+visual+' 颗   ·   净差 '+sign(board.losses-visual)+' 颗',1584,1258,28,pink,true,'right',1000);
      ['PERFECT','GREAT','GOOD','MISS'].forEach((grade,j)=>{
        const value=Object.values(board.missing).reduce((a,v)=>a+(v[grade]||0),0);
        const x=94+j*380;
        dot(x+10,1309,10,palette[grade]);
        text((j?grade:'绝赞落')+'  '+sign(value)+' 颗',x+36,1319,27,ink);
      });
      const note='顶屏 '+top.length+' 个检查点   ·   圆屏 '+steps.length+' 个差异时间窗   ·   计数差额未写成单颗判定';
      text(note,92,1378,25,muted,false,'left',1470);
        const tail=estimate?.closed_tail;
        const line=tail&&pred ?
          '画面上限 '+round(pred[1])+'%     →     加圆屏 '+round(estimate.counter_ceiling)+'%     →     末段推算 '+
            tail.display_range.map(round).join('–')+'%    ·    末段 CP +'+tail.remaining_cp :
          estimate?.status==='estimate' && pred ?
        '整曲估算上限     仅画面 '+round(pred[1])+'%     →     加圆屏 '+round(estimate.counter_ceiling)+'%'+
        (Number.isFinite(estimate.anchored_ceiling)?'     →     加途中顶屏 '+round(estimate.anchored_ceiling)+'%':'') :
        '候选重叠或读数不全时，请在复核页回看对应区间。';
      text(line,92,1429,26,purple,true,'left',1470);
    }
    const description = mirror ? '，'+mirror.label : '';
    cv.setAttribute('aria-label',data.title+description+'，'+status+(sparse?'，达成率未知，检出掉分 ':'，掉分 ')+total.drops+' 颗，待核 '+total.pending+' 颗');
  }
  const ready=Promise.all([
    ...Object.values(assets).map(img=>img.decode().catch(()=>{})),
    document.fonts?.ready
  ]);
  if (Object.keys(assets).length) ready.then(poster);
  $('#save').onclick = async () => {
    await ready;
    poster();
    $('#poster').toBlob(blob=>{
      if (!blob) {$('#wrap-poster').open=true; return;}
      const url=URL.createObjectURL(blob);
      const a=element('a');
      a.href=url;
      const labels = {'待核':'pending','绝赞':'BREAK'};
      const tags = [$('#kind').value, ...[...grades].map(g=>labels[g] || g)].filter(Boolean);
      a.download=[data.fileStem,...new Set(tags)].join('-')+'.png';
      document.body.append(a); a.click(); a.remove();
      setTimeout(()=>URL.revokeObjectURL(url),30000);
    },'image/png');
  };
  build();
  return {matches,setGrade,setKind};
}
