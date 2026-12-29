"""Independent DINOv2 runs on nested training manifests."""
import math,time,json,random,copy
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from PIL import Image,ImageFilter
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
from transformers import Dinov2ForImageClassification
from peft import get_peft_model,LoraConfig
from prepare import root,reports,resize,rgb,db,io

class Images(Dataset):
    def __init__(self,role,n,aug=False):
        self.rows=[dict(r) for r in db.execute('select * from samples where role=? and stage<=? order by row_id',(role,n if role=='train' else 10000))]
        self.aug=aug
        self.crop=T.Compose([T.RandomCrop(224),T.RandomHorizontalFlip()]) if aug else T.CenterCrop(224)
        self.tensor=T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['path']) as im:
            im=im.convert('RGB') if r['split']=='train' else resize(rgb(im))
        im=self.crop(im)
        if self.aug:
            p=random.random()
            if p<.25:
                buf=io.BytesIO()
                im.save(buf,'JPEG',quality=random.randint(65,95))
                im=Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
            elif p<.35: im=im.filter(ImageFilter.GaussianBlur(.6))
            elif p<.50: im=im.resize((144,144)).resize((224,224))
        return self.tensor(im),int(r['label']=='fake')

def network(kind,device='cuda'):
    m=Dinov2ForImageClassification.from_pretrained(str(root/'model'),local_files_only=True,num_labels=2)
    m.dinov2.requires_grad_(False)
    if kind!='A':
        names=[k for k,_ in m.named_modules() if k.endswith(('.query','.value')) and int(k.split('layer.')[1].split('.')[0])>=16]
        assert len(names)==16
        m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=names,modules_to_save=['classifier']))
        assert sum(p.numel() for p in m.parameters() if p.requires_grad)==266242
    return m.to(device)

@torch.inference_mode()
def predict(m,data):
    m.eval()
    logits=[]
    for x,y in DataLoader(data,batch_size=16):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=m(pixel_values=x.cuda()).logits.float()
        logits.append((z[:,1]-z[:,0]).cpu().numpy())
    return np.array([int(r['label']=='fake') for r in data.rows]),np.concatenate(logits)

def metrics(y,z):
    return dict(auc=float(roc_auc_score(y,z)),ap=float(average_precision_score(y,z)),
                f1=float(f1_score(y,z>=0)),fpr=float(np.mean(z[y==0]>=0)))

def fit(n,kind,seed=42):
    name=reports/f'{kind}_{n}_{seed}'
    result=name.with_suffix('.json')
    if result.exists(): return json.loads(result.read_text())
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats()
    m=network(kind)
    pilot=n==1000
    data=Images('train',n,kind=='C')
    if pilot:
        data.rows=sorted(data.rows,key=lambda r:r['hash'])[:64]
    else: assert len(data)==n
    val=data if pilot else Images('select',n)
    assert pilot or len(val)==6000
    train=DataLoader(data,batch_size=8,shuffle=True)
    params={k:p for k,p in m.named_parameters() if p.requires_grad}
    groups=[dict(params=[p for k,p in params.items() if ('classifier' in k)==head],lr=lr)
            for head,lr in [(True,5e-4),(False,1e-4)]]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    epochs=6 if pilot else 3
    steps=math.ceil(len(train)/4)*epochs
    warm=max(1,round(.05*steps))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda t: (t+1)/warm if t<warm else .5*(1+math.cos(math.pi*(t-warm)/(steps-warm))))
    history=[]
    for epoch in range(epochs):
        m.train()
        losses=[]
        start=time.time()
        for j,(x,y) in enumerate(train):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=m(pixel_values=x.cuda(),labels=y.cuda()).loss
            losses.append(loss.item())
            if not math.isfinite(losses[-1]): raise ValueError('nonfinite loss')
            (loss/min(4,len(train)-j//4*4)).backward()
            if (j+1)%4==0 or j+1==len(train):
                torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
                if pilot and j==3:
                    for key in ('lora_B','classifier'):
                        assert any(key in k and p.grad is not None and p.grad.abs().sum().item()>0 for k,p in params.items())
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
            if j%250==249: print(name,epoch,j,round(np.mean(losses),4),flush=True)
        elapsed=time.time()-start
        y,z=predict(m,val)
        row=dict(n=n,kind=kind,seed=seed,epoch=epoch+1,loss=float(np.mean(losses)),seconds=elapsed,
                 peak_GiB=torch.cuda.max_memory_allocated()/2**30,**metrics(y,z))
        print(row,flush=True)
        if not history or row['auc']>max(x['auc'] for x in history):
            torch.save({k:p.detach().cpu() for k,p in params.items()},name.with_suffix('.pt'))
            np.savez(name.with_suffix('.npz'),y=y,z=z)
        history.append(row)
    if pilot:
        if history[-1]['loss']>=history[0]['loss']: raise RuntimeError('pilot loss')
        m.load_state_dict(torch.load(name.with_suffix('.pt'),weights_only=True),strict=False)
        np.testing.assert_allclose(predict(m,val)[1],np.load(name.with_suffix('.npz'))['z'],atol=.001)
    result.write_text(json.dumps(history,indent=2))
    return history
