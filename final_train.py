"""Final B run. Launch or resume with python -u final_train.py."""
from pathlib import Path
import csv, gc, hashlib, json, math, random, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from train import Images, network, metrics, reports

extended='--125k' in sys.argv
cifake='--cifake' in sys.argv
if cifake and extended:
    raise ValueError('Choose one dataset')
out=reports/('extend_125k' if extended else 'final')
if cifake:
    from cifake import OUT as out, CifakeImages, compare
out.mkdir(exist_ok=True)
last=out/'last.pt'
N, BATCH, EPOCHS, PATIENCE, DELTA=100000,32,15,3,.001
if extended:
    N,EPOCHS=125000,3
if cifake:
    splits=json.loads((out/'split.json').read_text(encoding='utf8'))
    N=len(splits['train'])
STEPS=math.ceil(N/BATCH)

def save(path,state):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)

def report(history):
    if not history: return
    with (out/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for key in ['train_loss','val_loss']:
        ax.plot([r['epoch'] for r in history],[r[key] for r in history],marker='o',label=key)
    ax.set(xlabel='Epoch',ylabel='Cross entropy',xticks=range(1,len(history)+1))
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(out/'loss.png',dpi=160)
    plt.close(fig)

@torch.inference_mode()
def evaluate(model,data,micro):
    model.eval()
    scores=[]
    for x,_ in DataLoader(data,batch_size=2*micro):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(pixel_values=x.cuda()).logits.float()
        scores.append((logits[:,1]-logits[:,0]).cpu().numpy())
    y=np.array([int(r['label']=='fake') for r in data.rows])
    z=np.concatenate(scores).astype(float)
    loss=float(np.logaddexp(0,(1-2*y)*z).mean())
    if not math.isfinite(loss): raise ValueError('Invalid validation loss')
    return dict(val_loss=loss,**metrics(y,z))

def run(limit):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if cifake:
        train,val=CifakeImages(splits['train']),CifakeImages(splits['select'])
    else:
        train,val=Images('train',N),Images('select',N)
    assert len(train)==N and len(val)==6000
    assert sum(r['label']=='fake' for r in train.rows)==N//2
    keys=[r['hash'] for d in (train,val) for r in d.rows]
    assert len(keys)==len(set(keys))
    fingerprint=hashlib.sha256(''.join(keys).encode()).hexdigest()
    print('CIFAKE' if cifake else 'OpenFake',f'Final B: train={N} select=6000 seed=42',fingerprint)
    model=network('B')
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    groups=[dict(params=[p for k,p in params.items() if ('classifier' in k)==head],lr=lr)
            for head,lr in [(True,5e-4),(False,1e-4)]]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    total=STEPS*EPOCHS
    warm=round(.05*total)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:(t+1)/warm if t<warm else
            .5*(1+math.cos(math.pi*(t-warm)/(total-warm))))
    state=dict(epoch=0,step=0,loss_sum=0.,history=[],reference=math.inf,stale=0,
               best=math.inf,micro=limit,fingerprint=fingerprint)
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        state=ck['state']
        assert state['fingerprint']==fingerprint and set(ck['model'])==set(params)
        model.load_state_dict(ck['model'],strict=False)
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['gpu'])
        random.setstate(ck['random'])
        print('Resumed',state['epoch']+1,state['step'],'scheduler',sched.last_epoch)
        assert sched.last_epoch==state['epoch']*STEPS+state['step']
        del ck
    micro=state['micro']=min(limit,state['micro'])
    def weights():
        return {k:p.detach().cpu() for k,p in params.items()}
    def checkpoint():
        save(last,dict(state=state,model=weights(),optimizer=opt.state_dict(),
             scheduler=sched.state_dict(),cpu=torch.get_rng_state(),
             gpu=torch.cuda.get_rng_state(),random=random.getstate()))
    print('Micro batch',micro,'accumulation',BATCH//micro)
    while state['epoch']<EPOCHS and state['stale']<PATIENCE:
        epoch=state['epoch']+1
        model.train()
        order=torch.randperm(N,generator=torch.Generator().manual_seed(42+epoch)).tolist()
        loader=DataLoader(train,batch_size=micro,sampler=order[state['step']*BATCH:],
                          generator=torch.Generator().manual_seed(epoch))
        accum=BATCH//micro
        for i,(x,y) in enumerate(loader):
            group_size=min(BATCH,N-state['step']*BATCH)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(pixel_values=x.cuda(),labels=y.cuda()).loss/(group_size//micro)
            state['loss_sum']+=loss.item()*group_size/BATCH
            loss.backward()
            if (i+1)%accum and i+1<len(loader): continue
            torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state['step']+=1
            step=state['step']
            if step%100==0 or step in (5,10,STEPS):
                print(time.strftime('%H:%M:%S'),epoch,step,'/',STEPS,'train_loss',state['loss_sum']/step)
            if step%500==0 or step in (5,STEPS):
                checkpoint()
                if '--check' in sys.argv and epoch==1 and step==5: return
        row=dict(epoch=epoch,train_loss=state['loss_sum']*BATCH/N,**evaluate(model,val,micro))
        if extended:
            with np.load(reports/'B_100000_42.npz') as ref:
                y,z=ref['y'],ref['z'].astype(float)
                assert np.array_equal(y,[int(r['label']=='fake') for r in val.rows])
                row['baseline']=float(np.logaddexp(0,(1-2*y)*z).mean())
                row['delta_vs_100k']=row['val_loss']-row['baseline']
        print(row)
        v=row['val_loss']
        if v<state['best']:
            save(out/'best.pt',weights())
            state.update(best=v,best_epoch=epoch)
        if v<state['reference']-DELTA:
            state.update(reference=v,stale=0)
        else:
            state['stale']+=1
        state['history'].append(row)
        state.update(epoch=epoch,step=0,loss_sum=0.)
        checkpoint()
        report(state['history'])
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=False)
    report(state['history'])
    print('Finished. Best epoch',state['best_epoch'],'validation loss',state['best'])
    if cifake:
        compare(model, splits['test'], micro)

if __name__=='__main__':
    import msvcrt
    with (out/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        limit=8
        while True:
            try:
                run(limit)
                break
            except torch.cuda.OutOfMemoryError:
                if last.exists():
                    limit=min(limit,torch.load(last,map_location='cpu',weights_only=True)['state']['micro'])
                if limit==1: raise
                limit//=2
                print('CUDA OOM: retry with micro batch',limit)
            gc.collect()
            torch.cuda.empty_cache()
