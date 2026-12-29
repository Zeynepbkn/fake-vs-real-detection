"""CIFAKE data and GPU queue. Run python -u cifake.py."""
import hashlib
import io
import json
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

OUT = Path('reports/cifake')
ARCHIVE = Path('local/cifake/data.zip')


def prepare():
    from PIL import Image
    groups = {}
    seen = set()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for split in ('test', 'train'):
            for label in ('REAL', 'FAKE'):
                prefix = f'{split}/{label}/'
                names = sorted(n for n in archive.namelist() if n.startswith(prefix))
                assert len(names) == (10000 if split == 'test' else 50000)
                rows = []
                for name in names:
                    with Image.open(io.BytesIO(archive.read(name))) as im:
                        assert im.size == (32, 32)
                        digest = hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
                    if split == 'train' and digest in seen:
                        continue
                    seen.add(digest)
                    rows.append(dict(path=name, label=label.lower(), hash=digest))
                print(prefix, len(rows), 'retained')
                groups[split, label] = rows
    rng = random.Random(42)
    count = min(len(groups['train', label]) for label in ('REAL', 'FAKE')) - 3000
    count -= count % 4
    assert count > 0
    data = dict(train=[], select=[], test=[])
    for label in ('REAL', 'FAKE'):
        rows = groups['train', label]
        rng.shuffle(rows)
        data['select'].extend(rows[:3000])
        data['train'].extend(rows[3000:3000+count])
        data['test'].extend(groups['test', label])
    print('CIFAKE', {key:len(rows) for key, rows in data.items()})
    tmp = OUT/'split.tmp'
    tmp.write_text(json.dumps(data), encoding='utf8')
    tmp.replace(OUT/'split.json')


def launch():
    import msvcrt
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        prepare()
        while True:
            free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                       '--format=csv,noheader,nounits'], text=True).splitlines()[0])
            print(time.strftime('%H:%M:%S'), 'Free GPU memory (MiB)', free)
            if free >= 5500:
                break
            time.sleep(60)
        subprocess.run([sys.executable, '-u', 'final_train.py', '--cifake'], check=True)


class CifakeImages:
    def __init__(self, rows):
        from torchvision import transforms as T
        self.rows = rows
        self.archive = zipfile.ZipFile(ARCHIVE)
        self.transform = T.Compose([T.CenterCrop(224), T.ToTensor(),
            T.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        from prepare import resize
        row = self.rows[index]
        with Image.open(io.BytesIO(self.archive.read(row['path']))) as im:
            return self.transform(resize(im.convert('RGB'))), int(row['label']=='fake')


def compare(model, rows, micro):
    import csv
    import numpy as np
    import torch
    from train import Images, metrics
    tests = {'CIFAKE': CifakeImages(rows), 'OpenFake': Images('test', 10000)}
    assert len(tests['OpenFake']) == 10000 and len(rows) == 20000
    results = []
    model.eval()
    for name, path in [('CIFAKE', OUT/'best.pt'),
                       ('OpenFake100k', Path('reports/final/best.pt')),
                       ('OpenFake125k', Path('reports/extend_125k/best.pt'))]:
        weights = torch.load(path, map_location='cpu', weights_only=True)
        assert set(weights) == {k for k,p in model.named_parameters() if p.requires_grad}
        model.load_state_dict(weights, strict=False)
        for dataset, data in tests.items():
            scores = []
            with torch.inference_mode():
                for x,_ in torch.utils.data.DataLoader(data, batch_size=2*micro):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(pixel_values=x.cuda()).logits.float()
                    scores.append((logits[:,1]-logits[:,0]).cpu().numpy())
            z = np.concatenate(scores)
            y = np.array([int(r['label']=='fake') for r in data.rows])
            results.append(dict(model=name, test=dataset, n=len(y),
                                accuracy=float(((z>=0)==y).mean()), **metrics(y,z)))
            print(results[-1])
            with (OUT/'comparison.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)


if __name__ == '__main__':
    launch()
