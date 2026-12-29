"""Summarize the saved, paired predictions from evaluate_cifake.py."""
from pathlib import Path
import csv
import json
import sys
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, f1_score,
                             average_precision_score, precision_score, recall_score)

training = 'OpenFake' if '--openfake' in sys.argv else 'CIFAKE'
out = Path('reports/karsilastirma')/training.lower()
meta = json.loads((out/'checkpoints.json').read_text())
names = dict(resnet50='ResNet50', se_resnet50='SE-ResNet50',
             frozen='Frozen DINOv2', lora='DINOv2 + LoRA')
colors = ['#32496a','#de7139','#8161a9','#008477']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#142e46',
                     'axes.labelcolor':'#142e46','axes.spines.top':False,'axes.spines.right':False})


def load(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def paired(test, hashes, a, b, correct):
    # Resample identical RGB hashes together, preserving pairing across models.
    d = correct[a].astype(int)-correct[b].astype(int)
    _, idx = np.unique(hashes,return_inverse=True)
    groups, counts = np.unique(np.stack([np.bincount(idx,weights=d),np.bincount(idx)],axis=1),
                               axis=0,return_counts=True)
    samples = np.random.default_rng(42).multinomial(len(set(hashes)),counts/counts.sum(),10000) @ groups
    lo,hi = np.percentile(100*samples[:,0]/samples[:,1],[2.5,97.5])
    return dict(test=test,model_a=names[a],model_b=names[b],accuracy_delta_pp=100*d.mean(),
                ci95_low=lo,ci95_high=hi,only_a_correct=int(sum(d==1)),only_b_correct=int(sum(d==-1)))


def figures(pdf, test, y, scores):
    fig,axes = plt.subplots(2,2,figsize=(11,8))
    fig.subplots_adjust(top=.83,bottom=.1,hspace=.53,wspace=.4)
    fig.suptitle(f'{test}  /  Hata matrisleri',fontsize=20,weight='bold',y=.97)
    fig.text(.5,.90,'Satırlar gerçek sınıfı, sütunlar tahmini gösterir. Yüzdeler satır içindeki paydır.   •   Eşik 0,5',ha='center')
    for ax,(k,z) in zip(axes.flat,scores.items()):
        cm = confusion_matrix(y,z>=0)
        norm = cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(norm,cmap='Blues',aspect='auto',vmin=0,vmax=1)
        ax.set_title(names[k],weight='bold')
        ax.set_xticks([0,1],['Gerçek','Sahte'])
        ax.set_yticks([0,1],['Gerçek','Sahte'])
        for (i,j),v in np.ndenumerate(norm):
            ax.text(j,i,f'{cm[i,j]}\n%{100*v:.2f}'.replace('.',','),ha='center',va='center',
                    fontsize=13,color='white' if v>.55 else '#122e45')
    fig.savefig(out/f'{test}_matris.png',dpi=165)
    pdf.savefig(fig)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,6))
    fig.subplots_adjust(top=.79,bottom=.25,wspace=.3)
    fig.suptitle(f'{test}  /  ROC eğrileri',weight='bold',fontsize=20,y=.95)
    for ax,zoom in zip(axes,[False,True]):
        ax.plot([0,1],[0,1],'--',color='#a4acb1',lw=1)
        for (k,z),color in zip(scores.items(),colors):
            x,t,_ = roc_curve(y,z)
            ax.plot(x,t,lw=1.8,label=f'{names[k]}   {roc_auc_score(y,z):.5f}',color=color)
            tn,fp,fn,tp = confusion_matrix(y,z>=0).ravel()
            ax.scatter(fp/(fp+tn),tp/(tp+fn),s=35,c=color,zorder=5,edgecolor='white',lw=.6)
        ax.set(xlim=(0,.1 if zoom else 1),ylim=(.9 if zoom and test==training=='CIFAKE' else 0,1.005),
               xlabel='Yanlış pozitif oranı',ylabel='Duyarlılık',
               title='Düşük yanlış alarm bölgesi' if zoom else 'Tüm eşikler')
        ax.grid(alpha=.16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.05),ncol=2,frameon=False)
    fig.text(.5,.025,'Lejantta ROC-AUC değerleri, eğrilerdeki noktalar ise 0,5 karar eşiğini gösterir.',ha='center',fontsize=9)
    fig.savefig(out/f'{test}_roc.png',dpi=165)
    pdf.savefig(fig)
    plt.close(fig)


def summary(pdf,results,differences):
    fig = plt.figure(figsize=(11,8))
    def text(x,y,s,size=11,**kw):
        fig.text(x,y,s,fontsize=size,**kw)
    def number(v,dec=2):
        return f'{v:.{dec}f}'.replace('.',',')
    text(.06,.936,training+' eğitimi  /  Dört modelin test sonuçları',21,weight='bold')
    count = '125.000' if training=='OpenFake' else '91.400'
    text(.06,.89,f'Tohum 42    •    {count} eğitim    •    6.000 doğrulama    •    Pozitif sınıf FAKE    •    Sabit eşik 0,5')
    for test,top in zip(dict.fromkeys(r['test'] for r in results),[.82,.535]):
        subset = [r for r in results if r['test']==test]
        label = '20.000 görüntü' if test=='CIFAKE' else '10.000 görüntü'
        if test!=training:
            label += ', dış test'
        text(.06,top,test+'    /    '+label,14,weight='bold',color='#00796e')
        xs = [.06,.34,.49,.61,.76,.92]
        for i,h in enumerate(['Model','Doğruluk','FAKE F1','ROC-AUC','Duyarlılık','Yanlış alarm']):
            text(xs[i],top-.043,h,10,weight='bold',ha='right' if i else 'left')
        for j,r in enumerate(subset):
            y=top-.085-j*.04
            text(xs[0],y,r['model'])
            for i,m in enumerate(['accuracy','f1','auc','recall','fpr'],1):
                v = number(r[m],5) if m=='auc' else '%'+number(100*r[m],3 if m=='accuracy' else 2)
                text(xs[i],y,v,ha='right')
    text(.06,.25,'Eşleştirilmiş doğruluk farkı   /   Yüzde puan ve %95 güven aralığı',13,weight='bold')
    for j,d in enumerate(differences):
        y=.21-.033*j
        text(.06,y,d['test'],10)
        text(.23,y,d['model_a']+'  −  '+d['model_b'],10)
        text(.66,y,number(d['accuracy_delta_pp'],3),10,ha='right')
        text(.74,y,'[ '+number(d['ci95_low'],3)+'  –  '+number(d['ci95_high'],3)+' ]',10)
    text(.06,.045,'10.000 bootstrap tekrarı. Aynı RGB özetleri birlikte örneklendi. Aralıklar eğitimler arası değişkenliği kapsamaz.',9)
    pdf.savefig(fig)
    plt.close(fig)


def combine_results(results):
    combined = load(out.parent/'cifake'/'comparison.csv') + results
    assert len({(r['train'],r['test'],r['model']) for r in combined})==len(combined)==16
    write('../tum_testler.csv',combined)


def main():
    results, differences = [], []
    plots, sources = [], []
    open_rows = {r['row_id']:r for r in pq.read_table('reports/test_10000.parquet').to_pylist()}
    with PdfPages(out/'grafikler.pdf') as pdf:
        tests = [('CIFAKE',20000,10000),('OpenFake',10000,4995)]
        for test,n,fakes in sorted(tests,key=lambda x:x[0]!=training):
            scores,correct = {},{}
            keys = None
            for k,title in names.items():
                folder = Path(meta[k]['checkpoint']).parent/'evaluation'/test
                rows = load(folder/'predictions.csv')
                ids = [(r['id'],r['hash'],r['label']) for r in rows]
                assert len(rows)==n==len(set(r['id'] for r in rows))
                assert keys is None or ids==keys
                keys = ids
                y = np.array([int(r['label']) for r in rows])
                z = scores[k] = np.array([float(r['logit_diff']) for r in rows])
                assert y.sum()==fakes and np.isfinite(z).all()
                p = z>=0
                assert np.array_equal(p,[int(r['prediction']) for r in rows])
                correct[k] = p==y
                if test=='OpenFake':
                    source = np.array([open_rows[r['id']]['model'] for r in rows])
                    for src in np.unique(source):
                        for cls in (0,1):
                            mask = (source==src)&(y==cls)
                            if mask.any():
                                sources.append(dict(model=title,source=src,label=cls,n=int(mask.sum()),
                                                    predicted_fake=int(p[mask].sum()),fake_rate=p[mask].mean()))
                tn,fp,fn,tp = map(int,confusion_matrix(y,p).ravel())
                result = dict(train=training,model=title,test=test,n=n,epoch=meta[k]['epoch'],
                              trainable=meta[k]['trainable'],threshold=.5,accuracy=correct[k].mean(),
                              precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p),
                              f1=f1_score(y,p),auc=roc_auc_score(y,z),ap=average_precision_score(y,z),
                              fpr=fp/(tn+fp),tn=tn,fp=fp,fn=fn,tp=tp)
                results.append(result)
                (folder/'metrics.json').write_text(json.dumps(result,indent=2))
                if k=='lora':
                    ref = next(r for r in load(Path('reports/cifake/comparison.csv'))
                               if r['model']==('OpenFake125k' if training=='OpenFake' else 'CIFAKE') and r['test']==test)
                    print('LoRA vs reference',test,{m:result[m]-float(ref[m]) for m in ('accuracy','auc','ap','f1','fpr')})
            for a,b in [('lora','frozen'),('se_resnet50','resnet50')]:
                differences.append(paired(test,[r[1] for r in keys],a,b,correct))
            plots.append((test,y,scores))
        summary(pdf,results,differences)
        for plot in plots:
            figures(pdf,*plot)
    write('comparison.csv',results)
    write('paired.csv',differences)
    write('openfake_sources.csv',sources)
    if training=='OpenFake':
        combine_results(results)


if __name__ == '__main__':
    main()
