"""Private shared training library. Store only labelled crops and review provenance."""
from pathlib import Path
from contextlib import closing
import hashlib, io, json, os, sqlite3, uuid
from PIL import Image
import calibrate, detector

def path():
    return Path(os.getenv('NOTESCOPE_LIBRARY') or Path.home()/'.notescope'/'practice.sqlite3').expanduser().resolve()

def connect():
    db=path()
    db.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(db,timeout=30)
    con.row_factory=sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS changes(
            id INTEGER PRIMARY KEY, batch TEXT NOT NULL, source TEXT NOT NULL, note INTEGER NOT NULL,
            review TEXT NOT NULL, revision INTEGER NOT NULL, human INTEGER NOT NULL, host TEXT,
            grade TEXT, decision TEXT, digest TEXT, png BLOB, removed INTEGER NOT NULL DEFAULT 0);
        CREATE UNIQUE INDEX IF NOT EXISTS live_review ON changes(review,revision,note) WHERE removed=0;
        CREATE INDEX IF NOT EXISTS note_history ON changes(source,note,removed,id);
        CREATE VIEW IF NOT EXISTS current AS
          SELECT a.* FROM changes a WHERE removed=0 AND NOT EXISTS
            (SELECT 1 FROM changes b WHERE b.source=a.source AND b.note=a.note AND b.removed=0 AND b.id>a.id);
    """)
    return con

def stats():
    db=path()
    result=dict(file=str(db),samples=0,videos=0,human=0,classes=dict.fromkeys(detector.CLASSES,0))
    if db.exists():
        with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=30)) as con, con:
            con.execute('BEGIN')
            result['samples'],result['videos'],result['human']=con.execute(
                'SELECT count(*),count(DISTINCT source),coalesce(sum(human),0) FROM current WHERE grade IS NOT NULL').fetchone()
            result['classes'].update(con.execute('SELECT grade,count(*) FROM current WHERE grade IS NOT NULL GROUP BY grade'))
    result['missing_classes']=[g for g,n in result['classes'].items() if not n]
    result['can_split']=result['videos']>=2
    return result

def sample(fn):
    data=fn.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        if im.format!='PNG' or im.size!=(180,140):raise ValueError('需要 180×140 PNG 训练帧')
        im.verify()
    return hashlib.sha256(data).hexdigest(),data

def collect(report,folder,edited=None):
    if report.get('mode')!='practice' or not report.get('training'):
        raise ValueError('仅允许训练采集任务入库')
    source=report['source']
    review=report['review_id']
    revision=report.get('revision',0)
    batch=uuid.uuid4().hex
    counts=dict(added=0,updated=0,withdrawn=0,protected=0,unchanged=0,skipped=0)
    if not report['rows']:return dict(batch=None,**counts)
    with closing(connect()) as con, con:
        con.execute('BEGIN IMMEDIATE')
        for r in report['rows']:
            i=r['noteId']
            if edited is not None and i not in edited:continue
            human=bool(r.get('human'))
            if type(i)!=int or i<=0:raise ValueError('无效编号')
            if report.get('review_scope')=='focused' and (not (human or r.get('verified')) or
                    r.get('captured') is False or r['decision'].get('grade')=='UNREVIEWED'):
                counts['skipped']+=1
                continue
            if r['decision']['noteId']!=i:raise ValueError('无效编号')
            if not (human or r['verified']):raise ValueError('采集尚未复核完毕')
            v=calibrate.validate(dict(i=i,kind=r.get('kind','BREAK'),q=r.get('q'),times=r.get('times',range(8)),slide=r.get('slide')),r['decision'],report.get('judge_display','auto'))
            boxed='box' in v
            if not boxed and not human:
                counts['skipped']+=1
                continue
            old=con.execute('SELECT human,grade,review,revision,decision,digest FROM current WHERE source=? AND note=?',(source,i)).fetchone()
            if old and old['human'] and not human:
                counts['protected']+=1
                continue
            if old and old['review']==review and old['revision']>revision:raise ValueError('训练库已有较新修订')
            digest,png=sample(folder/f"{i}-{v['frame']}.png") if boxed else (None,None)
            grade=v['grade'] if boxed else None
            decision=json.dumps(v,sort_keys=True)
            if old and old['human']==human and old['decision']==decision and old['digest']==digest:
                counts['unchanged']+=1
                continue
            # A human removal is a persistent decision even if no prior crop exists.
            con.execute("""INSERT INTO changes(batch,source,note,review,revision,human,host,grade,decision,digest,png)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (batch,source,i,review,revision,human,report['host'],grade,decision,digest,png))
            counts['withdrawn' if not boxed else 'updated' if old and old['grade'] else 'added']+=1
    return dict(batch=batch if counts['added']+counts['updated']+counts['withdrawn'] else None,**counts)

def undo(batch):
    with closing(connect()) as con, con:
        con.execute('BEGIN IMMEDIATE')
        changed=con.execute('UPDATE changes SET removed=1 WHERE batch=? AND removed=0',(batch,)).rowcount
        if not changed:raise ValueError('批次不存在或已撤销')
    return changed

def export(dest):
    import studio
    if not path().is_file():raise ValueError('训练库为空。公开版分析不会写入训练库。')
    with closing(connect()) as con, con:
        con.execute('BEGIN')
        rows=con.execute('SELECT id,source,note,decision,human,digest,review,host FROM current WHERE grade IS NOT NULL ORDER BY source,note')
        labels={}
        for r in rows:
            v=json.loads(r['decision'])
            studio.add_label(labels,r['digest'],r['id'],v,r['source'],r['human'],r['review'],r['host'])
        def copy_crop(key,target,digest):
            png=con.execute('SELECT png FROM changes WHERE id=?',(key,)).fetchone()[0]
            if hashlib.sha256(png).hexdigest()!=digest:raise ValueError('样本校验失败')
            target.write_bytes(png)
        return studio.write_dataset(dest,labels,copy_crop)
