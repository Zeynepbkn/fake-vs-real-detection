"""Reproduce the OpenFake evaluation protocol after CIFAKE model selection."""
import csv
import hashlib
import json
import msvcrt
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

import detector
from cifake import ARCHIVE, OUT

DEST = OUT / 'matched'
BASE = Path('reports/extend_125k')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decision(y, z):
    t = minimize_scalar(lambda t: np.logaddexp(0, (1-2*y)*z/t).mean(),
                        bounds=(.05, 20), method='bounded').x
    return float(t)


def threshold(y, z, t):
    fp, tp, cuts = roc_curve(y, expit(z/t), drop_intermediate=False)
    i = np.argmax(np.where(fp <= .05, tp, -1))
    assert 0 < cuts[i] < 1
    return dict(temperature=t, threshold=float(cuts[i]), validation_fpr=float(fp[i]))


def metrics(y, z, config):
    s = expit(z/config['temperature'])
    p = s >= config['threshold']
    tn, fp, fn, tp = map(int, confusion_matrix(y, p).ravel())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, fpr=fp/(fp+tn),
                accuracy=(tp+tn)/len(y), roc_auc=float(roc_auc_score(y,s)),
                average_precision=float(average_precision_score(y,s)),
                f1=float(f1_score(y,p)), precision=tp/max(1,tp+fp), recall=tp/(tp+fn))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def load_sets():
    val = pq.read_table('reports/validation_10000.parquet').to_pylist()
    sets = {role:[r for r in val if r['role']==role] for role in ('calibrate','threshold')}
    sets['OpenFake'] = pq.read_table('reports/test_10000.parquet').to_pylist()
    assert all(r['role']=='test' for r in sets['OpenFake'])
    assert len({r['hash'] for rows in sets.values() for r in rows}) == 14000
    data = json.loads((OUT/'split.json').read_text())
    sets['CIFAKE'] = data['test']
    assert not ({r['hash'] for r in data['test']} &
                {r['hash'] for k in ('train','select') for r in data[k]})
    assert list(map(len, sets.values())) == [2000,2000,10000,20000]
    return sets


def cached(rows, role, version):
    file = BASE / (('test' if role=='OpenFake' else role)+'_scores.jsonl')
    records = [json.loads(line) for line in file.read_text().splitlines()]
    assert all(r['version']==version for r in records)
    scores = {r['row_id']:r['z'] for r in records}
    assert len(scores)==len(rows)
    return np.array([scores[r['row_id']] for r in rows])


def score(net, rows, role, folder, archive):
    from concurrent.futures import ThreadPoolExecutor
    def read(r):
        cif = role=='CIFAKE'
        raw = archive.read(r['path']) if cif else Path(r['path']).read_bytes()
        im = detector.open_image(raw)
        assert hashlib.sha256(im.tobytes() if cif else raw).hexdigest()==r['hash']
        return np.array(detector.crop(im))
    key = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    target = folder / (role+'_'+key[:16]+'.bin')
    with target.open('a+b') as f, ThreadPoolExecutor(4) as pool:
        n = f.tell()//8
        assert n<=len(rows)
        f.truncate(n*8)
        for j in range(n,len(rows),16):
            z = detector.logits(net, list(pool.map(read,rows[j:j+16])))
            assert np.isfinite(z).all()
            f.write(z.astype('<f8').tobytes())
            f.flush()
            if j%800==0:
                print(time.strftime('%H:%M:%S'),role,j,len(rows),flush=True)
    return np.fromfile(target,dtype='<f8')


def run(check=False):
    sets = load_sets()
    results = []
    reference = json.loads((BASE/'test_metrics.json').read_text())
    assert digest(BASE/'best.pt')==reference['version']
    models = [('OpenFake125k',BASE),('CIFAKE',OUT),('OpenFake100k',Path('reports/final'))]
    if not check:
        models = [models[1],models[0],models[2]]
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name, src in models:
            version = digest(src/'best.pt')
            folder = DEST/name/version
            if not check:
                folder.mkdir(parents=True, exist_ok=True)
            net = None
            for role, rows in sets.items():
                if name=='OpenFake125k' and role!='CIFAKE':
                    z = cached(rows,role,version)
                else:
                    if net is None:
                        detector.WEIGHTS = src/'best.pt'
                        net = detector.model()
                        assert digest(src/'best.pt')==version
                    z = score(net,rows,role,folder,archive)
                y = np.array([int(r['label']=='fake') for r in rows])
                assert z.shape==y.shape and np.isfinite(z).all()
                if role=='calibrate':
                    t = decision(y,z)
                    continue
                if role=='threshold':
                    config = threshold(y,z,t)
                    if not check:
                        save(folder/'decision.json',dict(version=version,**config))
                    continue
                row = dict(model=name,test=role,n=len(y),version=version,
                           **config,**metrics(y,z,config))
                if name=='OpenFake125k' and role=='OpenFake':
                    for k,v in reference.items():
                        if k!='version':
                            assert abs(row[k]-v)<1e-10, (k,row[k],v)
                    print('OpenFake reference reproduced',row,flush=True)
                    if check:
                        return
                results.append(row)
                save(folder/(role+'_test_metrics.json'),row)
                print(row,flush=True)
                tmp = DEST/'comparison.tmp'
                with tmp.open('w', newline='') as f:
                    w = csv.DictWriter(f,fieldnames=list(row))
                    w.writeheader()
                    w.writerows(results)
                tmp.replace(DEST/'comparison.csv')
            del net


def wait_for_selection():
    print('Waiting for final CIFAKE weights and training lock release',flush=True)
    while True:
        with (OUT/'lock').open('a+b') as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                pass
            else:
                import torch
                state = torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)['state']
                if state['epoch']>=15 or state['stale']>=3:
                    print('Selected epoch',state['best_epoch'],flush=True)
                    return
        time.sleep(30)


if __name__=='__main__':
    import sys
    if '--check' in sys.argv:
        run(True)
    else:
        DEST.mkdir(exist_ok=True)
        with (DEST/'lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            run(True)
            wait_for_selection()
            run()
