"""Reproduce the two-way test audit, timing table and transfer figure from the project root."""
import csv
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

out = Path('reports/karsilastirma')
def read(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def seconds(p):
    lines = p.read_text(encoding='utf8').splitlines()
    events = [m.groups() for l in lines if (m:=re.search(
        r'(\d\d):(\d\d):(\d\d)(?: 20\d\d)? (\d+) (\d+) / (\d+) ',l))]
    start = next(t for t in events if t[3:5]==('1','5'))
    end = events[-1]
    assert end[4]==end[5]
    def sec(t):
        return 3600*int(t[0])+60*int(t[1])+int(t[2])
    return int(end[3]), (sec(end)-sec(start))%86400

data = read(out/'tum_testler.csv')
assert len(data)==len({(r['train'],r['model'],r['test']) for r in data})==16
models = dict(resnet50='ResNet50',se_resnet50='SE-ResNet50',frozen='Frozen DINOv2',lora='DINOv2 + LoRA')
totals = dict(resnet50=23512130,se_resnet50=26043122,frozen=304372738,lora=304638980)
ids,transfer,timing = {},[],[]
for train,other in [('CIFAKE','OpenFake'),('OpenFake','CIFAKE')]:
    meta = json.loads((out/train.lower()/'checkpoints.json').read_text())
    for k,model in models.items():
        folder = Path(meta[k]['checkpoint']).parent
        log = folder/'progress.log' if k!='lora' else Path('cifake_progress.log' if train=='CIFAKE' else 'extend_progress.log')
        epochs,duration = seconds(log)
        assert epochs==len(read(folder/'history.csv'))
        timing.append(dict(train=train,model=model,epochs=epochs,best=meta[k]['epoch'],
                           total=totals[k],trainable=meta[k]['trainable'],approx_seconds=duration,
                           seconds_per_epoch=round(duration/epochs,1),peak_gpu_mib='',log=log.as_posix()))
        scores=[]
        for test in (train,other):
            r=next(v for v in data if (v['train'],v['model'],v['test'])==(train,model,test))
            rows=read(folder/'evaluation'/test/'predictions.csv')
            index=[(v['id'],v['hash'],v['label']) for v in rows]
            assert ids.setdefault(test,index)==index and len(index)==int(r['n'])
            y=np.array([int(v['label']) for v in rows])
            z=np.array([float(v['logit_diff']) for v in rows])
            assert np.array_equal(z>=0,[int(v['prediction']) for v in rows])
            tn,fp,fn,tp=map(int,confusion_matrix(y,z>=0).ravel())
            check=dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(y),precision=tp/(tp+fp),
                       recall=tp/(tp+fn),fpr=fp/(tn+fp),f1=2*tp/(2*tp+fp+fn),
                       auc=roc_auc_score(y,z),ap=average_precision_score(y,z))
            assert all(abs(float(r[key])-val)<1e-10 for key,val in check.items())
            scores.append(check)
        a,b=scores
        transfer.append(dict(train=train,model=model,external=other,accuracy_in=a['accuracy'],
                             accuracy_out=b['accuracy'],drop_pp=round(100*(a['accuracy']-b['accuracy']),3),
                             auc_in=a['auc'],auc_out=b['auc'],auc_drop=round(a['auc']-b['auc'],8),
                             external_fpr=b['fpr'],external_recall=b['recall']))
write('maliyet.csv',timing)
write('aktarim.csv',transfer)
plt.rcParams.update({'font.size':10,'text.color':'#122e44','pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(12,6.6),sharey=True)
fig.subplots_adjust(top=.79,bottom=.16,left=.16,right=.98,hspace=.68,wspace=.17)
fig.text(.035,.925,'Test veri seti değişince başarı ne kadar düşüyor?',fontsize=19,weight='bold')
fig.text(.035,.86,'●  Aynı veri setinde test',color='#00766f',weight='bold')
fig.text(.27,.86,'●  Diğer veri setinde test',color='#ba4720',weight='bold')
for i in range(2):
    for j,metric in enumerate(('accuracy','auc')):
        ax=axes[i,j]
        group=transfer[i*4:i*4+4]
        ax.set_title(('CIFAKE → OpenFake' if not i else 'OpenFake → CIFAKE')+
                     ('    /    Doğruluk (%)' if not j else '    /    ROC-AUC'),weight='bold')
        ax.set_yticks(range(4),list(models.values())[::-1])
        ax.set_xlim(.31,1.12)
        ax.set_ylim(-.5,3.5)
        ax.set_xticks([.4,.5,.6,.7,.8,.9,1],['40','50','60','70','80','90','100'] if not j else ['0,4','0,5','0,6','0,7','0,8','0,9','1'])
        ax.axvline(.5,color='#93a2ad',linestyle=':')
        for y,r in enumerate(group[::-1]):
            a,b=r[metric+'_in'],r[metric+'_out']
            ax.plot([a,b],[y,y],color='#b6c7d1',lw=2)
            for v,side,color in [(a,1,'#00766f'),(b,-1,'#ba4720')]:
                ax.scatter(v,y,c=color,s=48,zorder=3)
                label=f'{v:.4f}' if j else f'{v*100:.3f}'
                ax.text(v+side*.018,y,label.replace('.',','),va='center',ha='left' if side==1 else 'right',color=color)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
fig.text(.035,.04,'Her satır aynı ağırlıklarla iki testi gösterir. Doğruluk için eşik 0,5. Kesikli çizgi %50 doğruluk veya 0,5 AUC düzeyidir.',fontsize=10)
for fmt in ('pdf','png'):
    fig.savefig(out/('aktarim.'+fmt),dpi=180)
