"""Train SE-ResNet50, then test all four OpenFake models and generate reports."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import time
import msvcrt

root = Path(__file__).resolve().parents[2]
run = Path(__file__).parent/'runs/42'
out = root/'reports/karsilastirma/openfake'


def step(script):
    print(time.ctime(), script, flush=True)
    subprocess.run([sys.executable, '-u', script, '--openfake'], cwd=root, check=True)


if __name__ == '__main__':
    run.mkdir(parents=True, exist_ok=True)
    with (run/'pipeline.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        step('se_resnet50/train.py')
        rows = list(csv.DictReader((run/'history.csv').read_text().splitlines()))
        best = json.loads((run/'selection.json').read_text())
        assert [int(r['epoch']) for r in rows] == [1,2,3]
        assert (run/'best.pt').is_file() and min(float(r['val_loss']) for r in rows)==best['val_loss']
        step('evaluate_cifake.py')
        step('report_cifake.py')
        results = list(csv.DictReader((out/'comparison.csv').read_text().splitlines()))
        assert len({(r['model'],r['test']) for r in results}) == len(results) == 8
        assert all(r['train']=='OpenFake' for r in results)
        print(time.ctime(), 'Finished OpenFake training and eight tests', flush=True)
