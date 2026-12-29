"""Evaluate four CIFAKE checkpoints on identical batches. Run from project root."""
import csv
import hashlib
import json
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from train import Images, network
from cifake import CifakeImages
from cifake_baseline import SPLIT, OPENFAKE
from resnet50.train import build as resnet
from se_resnet50.train import build as se

OUT = Path('reports/karsilastirma/cifake')
RUNS = {k: Path(k)/'runs/42' for k in ('resnet50','se_resnet50','frozen')}
RUNS['lora'] = Path('reports/cifake')
is_open = '--openfake' in sys.argv
if is_open:
    OUT = OUT.with_name('openfake')
    RUNS = {k: Path(k)/'openfake/runs/42' for k in ('resnet50','se_resnet50','frozen')}
    RUNS['lora'] = Path('reports/extend_125k')


def load_models():
    models, metadata = {}, {}
    for k, folder in RUNS.items():
        rows = list(csv.DictReader((folder/'history.csv').read_text().splitlines()))
        if is_open:
            assert [int(r['epoch']) for r in rows] == [1,2,3]
        best = min(rows, key=lambda r: float(r['val_loss']))
        if k != 'lora':
            selection = json.loads((folder/'selection.json').read_text())
            assert selection['epoch'] == int(best['epoch'])
            assert json.loads((folder/'config.json').read_text())['split_sha256'] == (OPENFAKE if is_open else SPLIT)
        path = folder/'best.pt'
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if k == 'lora' and '--new-checkpoints' not in sys.argv:
            assert sha == ('8693c28eb156d7a52cf474ac99a3d8aedfb327366a8c38285c699381798e7992'
                           if is_open else '5b6b0ce2e9675ce9a78d32cfeb4bcee605f08ee46efef1ad8add95e5231e8ad8')
        weights = torch.load(path, map_location='cpu', weights_only=True)
        if k in ('frozen','lora'):
            model = network('A' if k=='frozen' else 'B', device='cpu')
            assert set(weights) == {n for n,p in model.named_parameters() if p.requires_grad}
            model.load_state_dict(weights, strict=False)
        else:
            model = (resnet if k=='resnet50' else se)()[0]
            model.load_state_dict(weights)
        models[k] = model.cuda().eval()
        metadata[k] = dict(epoch=int(best['epoch']), sha256=sha, checkpoint=str(path),
                           trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
        print(k, metadata[k], flush=True)
    return models, metadata


def batches(data):
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(data),128):
            rows = pool.map(data.__getitem__, range(start,min(start+128,len(data))))
            for _ in range(min(128,len(data)-start)//16):
                group = [next(rows) for _ in range(16)]
                yield torch.stack([x for x,y in group]), [y for x,y in group]


@torch.inference_mode()
def evaluate(test, data, models):
    scores = {k:[] for k in models}
    start = time.monotonic()
    n = 0
    for x,labels in batches(data):
        assert labels == [int(r['label']=='fake') for r in data.rows[n:n+len(x)]]
        x = x.cuda()
        for k,model in models.items():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits = (model(pixel_values=x).logits if k in ('lora','frozen') else model(x)).float()
            scores[k].append(logits[:,1]-logits[:,0])
        n += len(x)
        if n%1000==0 or n==len(data) or n==16:
            torch.cuda.synchronize()
            print(time.ctime(),test,n,'/',len(data),round(time.monotonic()-start,1),'s',flush=True)
    assert n==len(data)
    for k,parts in scores.items():
        z = torch.cat(parts).cpu().numpy().astype(float)
        assert np.isfinite(z).all()
        path = RUNS[k]/'evaluation'/test/'predictions.csv'
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp = path.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf8') as f:
            w = csv.writer(f)
            w.writerow(['id','hash','label','logit_diff','prediction'])
            for r,v in zip(data.rows,z,strict=True):
                w.writerow([r.get('row_id',r['path']),r['hash'],int(r['label']=='fake'),v,int(v>=0)])
        tmp.replace(path)
        print(test,k,'accuracy',np.mean((z>=0)==[r['label']=='fake' for r in data.rows]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    raw = Path('reports/cifake/split.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SPLIT
    cif = CifakeImages(json.loads(raw)['test'])
    op = Images('test',10000)
    manifest = pq.read_table('reports/test_10000.parquet').to_pylist()
    assert len(cif)==20000 and len(op)==len(manifest)==10000
    key = lambda r:(r['row_id'],r['hash'],r['label'])
    assert sorted(map(key,manifest))==list(map(key,op.rows))
    models,meta = load_models()
    (OUT/'checkpoints.json').write_text(json.dumps(meta,indent=2))
    tests = [('CIFAKE',cif),('OpenFake',op)]
    for test,data in (tests[::-1] if is_open else tests):
        evaluate(test,data,models)
