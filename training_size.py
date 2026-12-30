"""Evaluate the saved DINOv2 + LoRA checkpoints of each training size on the same OpenFake test set.
No training. Writes reports/karsilastirma/training_size.csv"""
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evaluate_cifake import batches
from train import Images, metrics, network

W = {n: Path(f'reports/B_{n}_42.pt') for n in (10000, 25000, 50000, 100000)}
W[125000] = Path('reports/extend_125k/best.pt')


def validation(n):
    """Accuracy and AUC on the 6,000 validation images, from the training records."""
    if n < 125000:
        d = np.load(f'reports/B_{n}_42.npz')
        assert len(d['y']) == 6000
        return float(np.mean((d['z'] >= 0) == d['y'])), metrics(d['y'], d['z'])['auc']
    h = pd.read_csv('reports/extend_125k/history.csv')
    r = h.loc[h.val_loss.idxmin()]
    fp = round(r.fpr*3024)
    tp = r.f1*(fp+2976)/(2-r.f1)
    assert abs(tp-round(tp)) < 1e-6
    return (round(tp)+3024-fp)/6000, r.auc


if __name__ == '__main__':
    torch.set_num_threads(1)
    data = Images('test', 10000)
    assert len(data) == 10000
    models = {}
    for n, p in W.items():
        w = torch.load(p, map_location='cpu', weights_only=True)
        m = network('B', device='cpu')
        assert set(w) == {k for k, v in m.named_parameters() if v.requires_grad}
        m.load_state_dict(w, strict=False)
        models[n] = m.cuda().eval()
    z, done = {n: [] for n in W}, 0
    with torch.inference_mode():
        for x, _ in batches(data):
            x = x.cuda()
            for n, m in models.items():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o = m(pixel_values=x).logits.float()
                z[n].append((o[:, 1]-o[:, 0]).cpu())
            done += len(x)
            if done % 2000 == 0:
                print(done, flush=True)
    y = np.array([int(r['label'] == 'fake') for r in data.rows])
    rows = []
    for n in W:
        s = torch.cat(z[n]).numpy().astype(float)
        va, vauc = validation(n)
        t = metrics(y, s)
        rows.append(dict(n=n, sha256=hashlib.sha256(W[n].read_bytes()).hexdigest(), val_accuracy=va, val_auc=vauc,
                         test_accuracy=float(np.mean((s >= 0) == y)), test_auc=t['auc'], test_fpr=t['fpr'], test_recall=float(np.mean(s[y == 1] >= 0))))
        print(rows[-1], flush=True)
    if '--new-checkpoints' not in sys.argv:
        assert abs(rows[-1]['test_accuracy']-.9023) < 1e-9, 'recorded 125K result not reproduced'
        print('recorded 125K result reproduced')
    pd.DataFrame(rows).to_csv('reports/karsilastirma/training_size.csv', index=False)
