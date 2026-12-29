"""OpenFake v2.1. One verified shard at a time, durable nested subsets."""
import io, sqlite3, json, hashlib, shutil, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
from PIL import Image,ImageOps
from scipy.fft import dctn
from fetch import root,shard,files,REV

reports=Path('reports')
reports.mkdir(exist_ok=True)
root.mkdir(exist_ok=True)
db=sqlite3.connect(root/'data.sqlite',timeout=60)
db.row_factory=sqlite3.Row
db.executescript("""
CREATE TABLE IF NOT EXISTS samples(
 row_id TEXT PRIMARY KEY, hash TEXT UNIQUE, phash TEXT, split TEXT, label TEXT,
 model TEXT, type TEXT, source TEXT, path TEXT, bytes INTEGER, stage INTEGER DEFAULT 0,
 role TEXT, width INTEGER, height INTEGER, format TEXT);
CREATE TABLE IF NOT EXISTS done(split TEXT,idx INTEGER,PRIMARY KEY(split,idx));
""")
def rgb(im):
    im=ImageOps.exif_transpose(im)
    if 'A' in im.getbands() or 'transparency' in im.info:
        im=im.convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA',im.size,'white'),im).convert('RGB')
    return im.convert('RGB')

def resize(im):
    w,h=im.size
    return im.resize((w*256//min(w,h),h*256//min(w,h)),Image.Resampling.BICUBIC)

def phash(im):
    x=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS))
    low=dctn(x.astype(float))[:8,:8]
    return int.from_bytes(np.packbits(low>np.median(low)).tobytes(),'big')

def bands(h):
    for i in range(5):
        yield i,(h>>(13*i))&8191

def priority(key):
    return hashlib.sha256(('42:'+key).encode()).digest()

def ingest(split,idx,partial=None):
    if db.execute('select 1 from done where split=? and idx=?',(split,idx)).fetchone(): return
    path=shard(split,idx) if partial is None else root/files(split)[idx]["rfilename"]
    index=defaultdict(list)
    exact=set()
    for sha,p in db.execute('select hash,phash from samples'):
        exact.add(sha)
        h=int(p,16)
        for b in bands(h): index[b].append(h)
    counts=Counter()
    parquet=pq.ParquetFile(path) if partial is None else partial[0]
    start=time.time()
    for batch in parquet.iter_batches(row_groups=None if partial is None else partial[1],batch_size=6,columns=['image.bytes','row_id','label','model','type','image_sha256'],use_threads=False):
        if shutil.disk_usage('.').free<31*2**30: raise RuntimeError('Disk limit')
        for r in batch.to_pylist():
            data=r['image']['bytes']
            sha=hashlib.sha256(data).hexdigest()
            if sha!=r['image_sha256']: raise ValueError('SHA mismatch '+r['row_id'])
            if sha in exact:
                counts['duplicate']+=1
                continue
            try:
                with Image.open(io.BytesIO(data)) as im:
                    fmt,w,ht=im.format,*im.size
                    small=resize(rgb(im))
            except (OSError,ValueError,Image.DecompressionBombError):
                counts['broken']+=1
                continue
            h=phash(small)
            if any((h^prev).bit_count()<=4 for b in bands(h) for prev in index[b]):
                counts['near_excluded']+=1
                continue
            if split=='train':
                out=io.BytesIO()
                small.save(out,'PNG',compress_level=2)
                data=out.getvalue()
                with Image.open(io.BytesIO(data)) as check:
                    if check.tobytes()!=small.tobytes(): raise ValueError('PNG mismatch')
            dest=root/split/sha[:2]/(sha+('.png' if split=='train' else '.img'))
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(data)
            db.execute('insert into samples values(?,?,?,?,?,?,?,?,?,?,0,NULL,?,?,?)',
                       (r['row_id'],sha,format(h,'016x'),split,r['label'],r['model'],r['type'],path.name,str(dest),len(data),w,ht,fmt))
            exact.add(sha)
            for b in bands(h): index[b].append(h)
            counts[r['label']]+=1
        if sum(counts.values())%300==0: print(split,idx,counts,round(time.time()-start),flush=True)
    parquet.close()
    if partial is not None:
        db.commit()
        return
    db.execute('insert into done values(?,?)',(split,idx))
    db.commit()
    print('verified',path,counts,flush=True)
    if path.parent==root/'core' and path.suffix=='.parquet': path.unlink()

def take(rows,n,prior=()):
    """Proportional allocation with previous selections kept fixed."""
    groups=defaultdict(list)
    used=Counter()
    for r in rows: groups[r['label'],r['model']].append(r)
    for r in prior: used[r['label'],r['model']]+=1
    total=len(rows)+len(prior)
    if n>len(rows): raise ValueError('insufficient samples')
    quotas={k:(n+len(prior))*(len(v)+used[k])/total-used[k] for k,v in groups.items()}
    for v in groups.values(): v.sort(key=lambda r:priority(r['row_id']))
    result=[]
    for _ in range(n):
        key=max(quotas,key=lambda k:(quotas[k],k))
        result.append(groups[key].pop())
        quotas[key]-=1
        if not groups[key]: del quotas[key]
    return result

def prepare(split,n):
    def load(): return list(db.execute('select * from samples where split=?',(split,)))
    rows=load()
    if sum(r['stage']>0 for r in rows)>=n: return
    for i in range(len(files(split))):
        if (min(Counter(r['label'] for r in rows)[k] for k in ('fake','real'))>=n//2 if split=='train' else len(rows)>=n): break
        ingest(split,i)
        rows=load()
    def assign(items,role):
        db.executemany('update samples set stage=?,role=? where row_id=?',[(n,role,r['row_id']) for r in items])
    if split=='train':
        for label in ['real','fake']:
            prior=[r for r in rows if r['stage'] and r['label']==label]
            pool=[r for r in rows if not r['stage'] and r['label']==label]
            assign(take(pool,n//2-len(prior),prior),'train')
    elif split=='validation':
        pool=take(rows,n)
        for role,size in [('select',6000),('calibrate',2000),('threshold',2000)]:
            part=take(pool,size)
            assign(part,role)
            ids={r['row_id'] for r in part}
            pool=[r for r in pool if r['row_id'] not in ids]
    else: assign(take(rows,n),'test')
    db.commit()
    selected=[dict(r) for r in load() if r['stage']]
    assert len(selected)==n
    sizes=[r['bytes'] for r in selected]
    report=dict(revision=REV,n=n,labels=Counter(r['label'] for r in selected),
        roles=Counter(r['role'] for r in selected),models=Counter(r['model'] for r in selected),
        mean_KiB=np.mean(sizes)/1024,p95_KiB=np.percentile(sizes,95)/1024,
        free_GiB=shutil.disk_usage('.').free/2**30)
    name=reports/f'{split}_{n}'
    name.with_suffix('.json').write_text(json.dumps(report,indent=2))
    pq.write_table(pa.Table.from_pylist(selected),name.with_suffix('.parquet'))
    print(name,report['labels'],report['roles'],report['mean_KiB'],flush=True)

if __name__=='__main__': prepare('train',1000)
