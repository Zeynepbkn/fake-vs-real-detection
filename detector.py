from pathlib import Path
import json, hashlib, io
import numpy as np
from PIL import Image, ImageOps
from scipy.special import expit

OUT=Path('reports/extend_125k')
WEIGHTS=OUT/'best.pt'
def version():
    return hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()

def open_image(raw, external=False):
    with Image.open(io.BytesIO(raw)) as im:
        if external and (im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>25000000
                         or getattr(im,'n_frames',1)!=1 or max(im.size)>30*min(im.size)):
            raise ValueError('Unsupported image')
        pic=ImageOps.exif_transpose(im)
        if 'A' in pic.getbands() or 'transparency' in pic.info:
            pic=Image.alpha_composite(Image.new('RGBA',pic.size,'white'),pic.convert('RGBA'))
        return pic.convert('RGB')

def crop(pic):
    w,h=pic.size
    img=pic.resize((w*256//min(w,h),h*256//min(w,h)),Image.Resampling.BICUBIC)
    x,y=round((img.width-224)/2),round((img.height-224)/2)
    return img.crop((x,y,x+224,y+224))

def model():
    import torch
    from train import network
    net=network('B',device='cuda' if torch.cuda.is_available() else 'cpu')
    d=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    if set(d)!={k for k,p in net.named_parameters() if p.requires_grad}: raise ValueError('Checkpoint mismatch')
    net.load_state_dict(d,strict=False)
    return net.eval()

def logits(net,imgs):
    import torch
    from torchvision.transforms.functional import normalize
    dev=next(net.parameters()).device
    with torch.inference_mode():
        x=torch.from_numpy(np.stack(imgs)).permute(0,3,1,2).contiguous().float()/255
        x=normalize(x,[.485,.456,.406],[.229,.224,.225])
        z=net(pixel_values=x.to(dev)).logits.float()
        return (z[:,1]-z[:,0]).cpu().numpy().astype(float)

def analyze_index():
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import roc_curve,roc_auc_score,average_precision_score,confusion_matrix,f1_score
    net=model()
    ver=version()
    def read(r):
        data=Path(r['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==r['hash']
        return np.array(crop(open_image(data)))
    def score(rows,role):
        p=OUT/(role+'_scores.jsonl')
        done={}
        if p.exists():
            with p.open('rb+') as f:
                while True:
                    pos=f.tell()
                    line=f.readline()
                    if not line: break
                    if not line.endswith(b'\n'):
                        f.truncate(pos)
                        break
                    a=json.loads(line)
                    assert a['version']==ver
                    done[a['row_id']]=a['z']
        missing=[r for r in rows if r['row_id'] not in done]
        with ThreadPoolExecutor(4) as pool,p.open('a') as f:
            for j in range(0,len(missing),16):
                batch=missing[j:j+16]
                z=logits(net,list(pool.map(read,batch)))
                assert np.isfinite(z).all()
                for r,v in zip(batch,z):
                    done[r['row_id']]=float(v)
                    print(json.dumps(dict(row_id=r['row_id'],z=float(v),version=ver)),file=f)
                f.flush()
                if j%400==0: print(role,len(done),flush=True)
        return np.array([int(r['label']=='fake') for r in rows]),np.array([done[r['row_id']] for r in rows])
    def write(name,obj):
        tmp=OUT/(name+'.tmp')
        tmp.write_text(json.dumps(obj,indent=2))
        tmp.replace(OUT/(name+'.json'))
        print(obj,flush=True)
    val=pq.read_table('reports/validation_10000.parquet').to_pylist()
    y,z=score([r for r in val if r['role']=='calibrate'],'calibrate')
    temp=float(minimize_scalar(lambda t:np.logaddexp(0,(1-2*y)*z/t).mean(),bounds=(.05,20),method='bounded').x)
    y,z=score([r for r in val if r['role']=='threshold'],'threshold')
    fpr,tpr,thresholds=roc_curve(y,expit(z/temp),drop_intermediate=False)
    i=np.argmax(np.where(fpr<=.05,tpr,-1))
    threshold=float(thresholds[i])
    assert 0<threshold<1
    config=dict(version=ver,temperature=temp,threshold=threshold,validation_fpr=float(fpr[i]))
    write('decision',config)
    rows=pq.read_table('reports/test_10000.parquet').to_pylist()
    assert len(rows)==10000 and all(r['role']=='test' for r in rows)
    y,z=score(rows,'test')
    s=expit(z/temp)
    pred=s>=threshold
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred).ravel())
    write('test_metrics',dict(**config,tn=tn,fp=fp,fn=fn,tp=tp,fpr=fp/(fp+tn),accuracy=(tp+tn)/len(y),
        roc_auc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),f1=f1_score(y,pred)))
if __name__=='__main__': analyze_index()
