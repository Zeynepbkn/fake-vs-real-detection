"""Shared CIFAKE and OpenFake protocol. Use each model's train.py entry point."""
import argparse, contextlib, csv, hashlib, json, math, msvcrt, os, random, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from cifake import CifakeImages

ROOT = Path(__file__).resolve().parent
SPLIT = '4e87d9bc7fb11619b6c8d2e4ebd7f4ebe1e1b16471b8ddda8a81fbb55a768ab2'
CNN = '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'
OPENFAKE = 'e7bb2d4b10bd6b39844c56ef1494c9a2673b2e23c3d272f589272e89e8b1852c'


def resnet():
    from torchvision.models import resnet50
    path = ROOT / 'local/resnet50-11ad3fa6.pth'
    if hashlib.sha256(path.read_bytes()).hexdigest() != CNN:
        raise ValueError('Unexpected ResNet50 weights')
    model = resnet50(weights=None)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, data):
        self.log.write(data)
        self.log.flush()
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def launch(folder, build):
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--openfake', action='store_true')
    args = parser.parse_args()
    check = args.check
    os.chdir(ROOT)
    base = folder/'openfake' if args.openfake else folder
    out = base / ('check' if check else 'runs') / '42'
    out.mkdir(parents=True, exist_ok=True)
    mode = 'w' if check else 'a'
    with (out/'lock').open('a+b') as lock, (out/'progress.log').open(mode, encoding='utf8') as log, (out/'errors.log').open(mode, encoding='utf8') as err:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, err)):
            try:
                run(folder.name, build, check, out, args.openfake)
            except BaseException:
                traceback.print_exc(file=err)
                raise


def save(path, data):
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def report(out, state):
    history = state['history']
    (out/'selection.json').write_text(json.dumps(dict(
        epoch=state['best_epoch'], val_loss=state['best'], weights='best.pt',
        rule='minimum validation cross entropy'), indent=2))
    with (out/'history.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,4), layout='constrained')
    for key in ['train_loss','val_loss']:
        ax.plot([r['epoch'] for r in history], [r[key] for r in history], marker='o', label=key)
    ax.set(xlabel='Epoch', ylabel='Cross entropy')
    ax.legend()
    fig.savefig(out/'loss.png', dpi=160)
    plt.close(fig)


def forward(model, x, frozen):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        result = model(x.cuda())
        return (result.logits if frozen else result).float()


@torch.inference_mode()
def validate(model, data, frozen):
    model.eval()
    scores = []
    for x, _ in DataLoader(data, batch_size=16):
        logits = forward(model, x, frozen)
        scores.append((logits[:,1]-logits[:,0]).cpu().numpy())
    y = np.array([int(r['label']=='fake') for r in data.rows])
    z = np.concatenate(scores).astype(float)
    return dict(val_loss=float(np.logaddexp(0, (1-2*y)*z).mean()),
                auc=float(roc_auc_score(y,z)), ap=float(average_precision_score(y,z)),
                f1=float(f1_score(y,z>=0)), fpr=float(np.mean(z[y==0]>=0)))


def cifake_data(check):
    raw = (ROOT/'reports/cifake/split.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT:
        raise ValueError('CIFAKE split changed')
    rows = json.loads(raw)
    def dataset(key, n):
        items = rows[key]
        if check:
            items = [r for r in items if r['label']=='real'][:n//2] + [
                r for r in items if r['label']=='fake'][:n//2]
        return CifakeImages(items)
    train, val = dataset('train',40), dataset('select',16)
    for data in (train, val):
        if not set(r['path'] for r in data.rows).issubset(data.archive.namelist()):
            raise ValueError('Incomplete CIFAKE archive')
    return train, val


def openfake_data(check):
    from train import Images
    train, val = Images('train',125000), Images('select',125000)
    hashes = [r['hash'] for data in (train,val) for r in data.rows]
    if len(set(hashes)) != 131000 or hashlib.sha256(''.join(hashes).encode()).hexdigest() != OPENFAKE:
        raise ValueError('OpenFake split differs from the 125K LoRA run')
    for data,n,real,limit in ((train,125000,62500,20),(val,6000,3024,8)):
        if len(data)!=n or sum(r['label']=='real' for r in data.rows)!=real:
            raise ValueError('Unexpected OpenFake class counts')
        if check:
            data.rows = [r for label in ('real','fake') for r in
                         [x for x in data.rows if x['label']==label][:limit]]
    return train, val


def run(name, build, check, out, openfake=False):
    print(time.ctime(), name, out)
    train, val = openfake_data(check) if openfake else cifake_data(check)
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    frozen = name == 'frozen'
    model, head = build()
    model.cuda()
    body = [p for p in model.parameters() if p.requires_grad and
            all(p is not h for h in head.parameters())]
    groups = [dict(params=head.parameters(), lr=5e-4)]
    if body:
        groups.append(dict(params=body, lr=1e-4))
    config = dict(model=name, adapter=None, seed=42, check=check, split_sha256=SPLIT,
                  train=len(train), select=len(val), batch=32, micro=8,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  total=sum(p.numel() for p in model.parameters()),
                  initialization='local/model' if frozen else CNN,
                  optimizer='AdamW', head_lr=5e-4, body_lr=None if frozen else 1e-4,
                  weight_decay=.01, warmup=.05, scheduler='cosine', patience=3, delta=.001,
                  epochs=1 if check else 15, criterion='cross_entropy',
                  preprocessing='bicubic 256, center crop 224, ImageNet normalization')
    if openfake:
        config.update(dataset='OpenFake', split_sha256=OPENFAKE, epochs=1 if check else 3,
                      preprocessing='Images, short edge 256, center crop 224, ImageNet normalization')
    path = out/'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Run configuration changed')
    path.write_text(json.dumps(config,indent=2))
    print(config)
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    steps = math.ceil(len(train)/32)
    total = steps*config['epochs']
    warm = max(1, round(.05*total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t+1)/warm if t<warm else
            .5*(1+math.cos(math.pi*(t-warm)/(total-warm))))
    state = dict(epoch=0, step=0, loss=0., history=[], reference=math.inf, stale=0, best=math.inf)
    last = out/'last.pt'

    def weights():
        if frozen:
            return {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
        return model.state_dict()

    def restore():
        ck = torch.load(last, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model'], strict=not frozen)
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['gpu'])
        state.update(ck['state'])
        assert sched.last_epoch == state['epoch']*steps+state['step']
        print('Restored epoch and step', state['epoch'], state['step'])

    def checkpoint():
        save(last, dict(state=state, model=weights(), optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(), cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state()))

    if last.exists() and not check:
        restore()
    while state['epoch'] < config['epochs'] and state['stale'] < 3:
        epoch = state['epoch']+1
        model.train()
        if frozen:
            model.dinov2.eval()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(42+epoch)).tolist()
        loader = DataLoader(train, batch_size=8, sampler=order[state['step']*32:],
                            generator=torch.Generator().manual_seed(epoch))
        for i,(x,y) in enumerate(loader):
            size = min(32, len(train)-state['step']*32)
            loss = nn.functional.cross_entropy(forward(model,x,frozen),y.cuda())
            state['loss'] += loss.item()*len(x)
            (loss*(len(x)/size)).backward()
            if (i+1)%4 and i+1<len(loader):
                continue
            if check:
                assert x.shape[1:] == (3,224,224)
                assert all((p.grad is not None)==p.requires_grad for p in model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state['step'] += 1
            step = state['step']
            if step%100==0 or step in (1,5,steps):
                print(time.ctime(),epoch,step,'/',steps,'loss',state['loss']/min(step*32,len(train)))
            if check and step==1:
                checkpoint()
                restore()
            elif not check and (step%500==0 or step==5):
                checkpoint()
        row = dict(epoch=epoch, train_loss=state['loss']/len(train), **validate(model,val,frozen))
        print(row)
        v = row['val_loss']
        if v < state['best']:
            save(out/'best.pt', weights())
            state.update(best=v, best_epoch=epoch)
        if v < state['reference']-.001:
            state.update(reference=v, stale=0)
        else:
            state['stale'] += 1
        state['history'].append(row)
        state.update(epoch=epoch,step=0,loss=0.)
        checkpoint()
        report(out,state)
    report(out,state)
    print('Finished. Best epoch',state['best_epoch'],'validation loss',state['best'])
