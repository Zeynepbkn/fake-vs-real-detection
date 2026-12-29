from pathlib import Path
import requests,hashlib,time,random,shutil,os
REV='d55c35d7425ae688a161c5026000352e0e91d331'
MODEL='47b73eefe95e8d44ec3623f8890bd894b6ea2d6c'
root=Path('local')
def get(url,path,digest=None):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    if not path.exists():
        for attempt in range(10):
            start=tmp.stat().st_size if tmp.exists() else 0
            try:
                with requests.get(url,headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(20,90)) as r:
                    r.raise_for_status()
                    if start and r.status_code!=206: start=0
                    size=int(r.headers.get('Content-Length',0))+start
                    print(path,start,size,flush=True)
                    if shutil.disk_usage('.').free<31*2**30+size-start: raise RuntimeError('disk limit')
                    with tmp.open('ab' if start else 'wb') as f:
                        for b in r.iter_content(1024**2):
                            f.write(b)
                            if f.tell()%(256*1024**2)==0: print(path,f.tell(),flush=True)
                    if size>start and tmp.stat().st_size!=size: raise requests.ConnectionError()
                    tmp.replace(path)
                    break
            except requests.RequestException as e:
                print(type(e).__name__,flush=True)
                time.sleep(3+attempt)
    if digest:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest: raise ValueError(path)
    return path
def files(split):
    import json
    cache=root/'index.json'
    if not cache.exists():
        get('https://huggingface.co/api/datasets/ComplexDataLab/OpenFake/revision/'+REV+'?blobs=true',cache)
    rows=[x for x in json.loads(cache.read_bytes())['siblings'] if x['rfilename'].startswith('core/'+split+'-')]
    random.Random(42).shuffle(rows)
    return rows
def shard(split,i):
    row=files(split)[i]
    name=row['rfilename']
    return get('https://huggingface.co/datasets/ComplexDataLab/OpenFake/resolve/'+REV+'/'+name,root/name,row['lfs']['sha256'])
def model():
    for name in ('config.json','preprocessor_config.json','model.safetensors'):
        get('https://huggingface.co/facebook/dinov2-large/resolve/'+MODEL+'/'+name,root/'model'/name,'399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23' if name.endswith('safetensors') else None)
if __name__=='__main__':
    print(files('train')[0])
    shard('train',0)
    model()
