"""Model comparison and research views for the local Streamlit app."""
import hashlib
import json
import random
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import expit

from detector import crop, open_image
from photo_url import fetch_photo, MAX
from cifake import ARCHIVE

ROOT = Path('reports/karsilastirma')
SETS = ('OpenFake', 'CIFAKE')
NAMES = dict(resnet50='ResNet50', se_resnet50='SE-ResNet50',
             frozen='Frozen DINOv2', lora='DINOv2 + LoRA')


def checkpoints():
    for train in SETS:
        meta = json.loads((ROOT/train.lower()/'checkpoints.json').read_text())
        for key in NAMES:
            yield train, key, meta[key]


@st.cache_data(show_spinner=False, max_entries=2)
def archive_scores(test):
    if test=='OpenFake':
        df=pd.read_parquet('reports/test_10000.parquet',columns=['row_id','label','path','model','hash'])
        df=df.rename(columns={'row_id':'id'})
    else:
        df=pd.DataFrame(json.loads(Path('reports/cifake/split.json').read_text())['test'])
        df['id']=df.path
        df['model']=df.label.map({'real':'CIFAR-10','fake':'Stable Diffusion'})
    df['number']=np.arange(1,len(df)+1)
    df['label']=df.label.map({'real':0,'fake':1})
    for train,key,meta in checkpoints():
        path=Path(meta['checkpoint']).parent/'evaluation'/test/'predictions.csv'
        a=pd.read_csv(path).set_index('id',verify_integrity=True).loc[df.id]
        z=a.logit_diff.to_numpy()
        if not (np.array_equal(a['hash'],df['hash']) and np.array_equal(a.label,df.label)
                and np.isfinite(z).all() and np.array_equal(z>=0,a.prediction)):
            raise ValueError('Tahmin ve test verisi eşleşmedi.')
        df[train+key]=z
    return df.set_index('number')


def show_scores(pic, scores, truth, caption):
    a,b=st.columns([1,1.55],gap='large')
    with a:
        preview=pic.copy()
        preview.thumbnail((950,850))
        st.image(preview,width='stretch')
        st.caption(caption)
        if truth is not None:
            st.write('**Referans** · '+('Yapay zekâ üretimi' if truth else 'Gerçek'))
            st.metric('Doğru tahmin',f'{sum((z>=0)==truth for z in scores.values())} / 8')
        else:
            st.info('Referans etiketi yok. Tahminlerin doğruluğu bilinmiyor.')
    with b:
        records=[]
        for (train,key),z in scores.items():
            pred=int(z>=0)
            records.append({'Eğitim':train,'Model':NAMES[key],
                'Sahte skoru':float(expit(z)*100),'Karar':'Sentetik' if pred else 'Gerçek',
                'Sonuç':'—' if truth is None else ('✅ Doğru' if pred==truth else '❌ Yanlış')})
        st.dataframe(pd.DataFrame(records),hide_index=True,width='stretch',
            column_config={'Sahte skoru':st.column_config.ProgressColumn(
                'Sahte skoru',format='%.2f%%',min_value=0,max_value=100)})
        st.caption('Her satır ayrı bir eğitim koşusu. Ham skor ≥ %50 ise karar sentetik. '
                   'Skorlar kalibre edilmedi. Ana analiz ekranı farklı bir eşik kullanır.')
        with st.expander('Modelin gördüğü merkez kırpması'):
            st.image(crop(pic),width=224)


def archive_view(test):
    df=archive_scores(test)
    columns=[t+k for t in SETS for k in NAMES]
    votes=(df[columns]>=0).sum(axis=1)
    key='cmp_'+test
    def demo():
        st.session_state[key]=9
        for name in ('cmp_filter','cmp_label','cmp_source'):
            st.session_state[name]='Tümü'
    if test=='OpenFake':
        st.button('Sunumdaki kuş fotoğrafını aç · #00009',on_click=demo)
    a,b,c=st.columns(3)
    choice=a.selectbox('Tahmin filtresi',['Tümü','Modeller ayrışıyor','Hepsi doğru','Hepsi yanlış',
        'İki LoRA farklı karar verdi'],key='cmp_filter')
    label=b.selectbox('Gerçek etiket',['Tümü','Gerçek','Sentetik'],key='cmp_label')
    source=c.selectbox('Kaynak',['Tümü']+sorted(df.model.unique()),key='cmp_source')
    ok=votes.between(0,8)
    if choice=='Modeller ayrışıyor': ok=votes.between(1,7)
    if choice=='Hepsi doğru': ok=votes==df.label*8
    if choice=='Hepsi yanlış': ok=votes==(1-df.label)*8
    if choice.startswith('İki LoRA'): ok=(df.OpenFakelora>=0)!=(df.CIFAKElora>=0)
    if label!='Tümü': ok &= df.label==int(label=='Sentetik')
    if source!='Tümü': ok &= df.model==source
    ids=df.index[ok].tolist()
    if not ids:
        st.info('Bu filtrelere uyan görüntü bulunamadı.')
        return
    if st.session_state.get(key) not in ids:
        st.session_state[key]=ids[0]
    def move(step):
        st.session_state[key]=ids[(ids.index(st.session_state[key])+step)%len(ids)] if step else random.choice(ids)
    left,right=st.columns([1,1.55],vertical_alignment='bottom')
    number=left.selectbox(f'{test} · {len(ids)} sonuç',ids,key=key,format_func=lambda n:f'#{n:05d}')
    for col,txt,step in zip(right.columns(3),['← Önceki','Rastgele','Sonraki →'],[-1,0,1]):
        col.button(txt,key='cmp'+txt,on_click=move,args=(step,),width='stretch')
    row=df.loc[number]
    if test=='CIFAKE':
        with zipfile.ZipFile(ARCHIVE) as archive:
            pic=open_image(archive.read(row.path))
        raw=pic.tobytes()
    else:
        raw=Path(row.path).read_bytes()
        pic=open_image(raw)
    if hashlib.sha256(raw).hexdigest()!=row['hash']:
        st.error('Görüntü özeti eşleşmedi. Tahminler gösterilemiyor.')
        return
    scores={(t,k):row[t+k] for t in SETS for k in NAMES}
    show_scores(pic,scores,int(row.label),f'{test} · #{number:05d} · {row.model} · Kayıtlı test tahminleri')


@st.cache_resource
def inference_lock():
    return threading.Lock()


def predict_all(pic,progress):
    import torch
    from torchvision.transforms.functional import normalize,to_tensor
    from train import network
    from resnet50.train import build as resnet
    from se_resnet50.train import build as se
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    x=normalize(to_tensor(crop(pic)),[.485,.456,.406],[.229,.224,.225])[None].to(dev)
    scores={}
    with inference_lock(),torch.no_grad():
        for i,(t,k,meta) in enumerate(checkpoints()):
            progress(i,t+' · '+NAMES[k])
            path=Path(meta['checkpoint'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
                raise ValueError('Ağırlık sürümü uyuşmuyor')
            weights=torch.load(path,map_location='cpu',weights_only=True)
            dino=k in ('frozen','lora')
            if dino:
                net=network('A' if k=='frozen' else 'B',device='cpu')
                if set(weights)!={n for n,p in net.named_parameters() if p.requires_grad}:
                    raise ValueError('Başlık veya adaptör eksik')
            else:
                net=(resnet if k=='resnet50' else se)()[0]
            net.load_state_dict(weights,strict=not dino)
            net.to(dev).eval()
            with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda' and torch.cuda.is_bf16_supported()):
                result=net(x)
                z=(result.logits if dino else result).float()
            scores[t,k]=float((z[0,1]-z[0,0]).item())
            del weights,net,result,z
    return scores


def compare():
    st.subheader('Aynı görüntü, sekiz model')
    mode=st.radio('Karşılaştırma kaynağı',[*SETS,'Fotoğraf yükle','Bağlantıdan al'],horizontal=True)
    if mode in SETS:
        archive_view(mode)
        return
    ref=st.radio('Referans etiketi',['Bilinmiyor','Gerçek','Sentetik'],horizontal=True)
    if mode=='Fotoğraf yükle':
        file=st.file_uploader('Görüntü seç',type=['jpg','jpeg','png','webp'],key='cmp_upload',max_upload_size=15)
        if not file:return
        raw=file.getvalue()
    else:
        url=st.text_input('HTTPS görüntü adresi',key='cmp_url')
        if st.button('Görüntüyü getir'):
            st.session_state.pop('cmp_download',None)
            try:st.session_state.cmp_download=(url,fetch_photo(url))
            except Exception:st.error('Görüntü alınamadı. Herkese açık bir HTTPS görüntü adresi girin.')
        saved=st.session_state.get('cmp_download')
        if not saved or saved[0]!=url:return
        raw=saved[1]
    try:
        if len(raw)>MAX:raise ValueError
        pic=open_image(raw,external=True)
    except Exception:
        st.error('Geçersiz görsel. En fazla 15 MB, 25 megapiksel ve tek kare kullanın.')
        return
    token=hashlib.sha256(raw).hexdigest()
    if st.button('Sekiz modeli çalıştır',type='primary'):
        bar=st.progress(0,text='Modeller sırayla yükleniyor…')
        try:
            scores=predict_all(pic,lambda i,msg:bar.progress(i/8,text=msg))
            st.session_state.cmp_live=(token,scores)
        finally:bar.empty()
    result=st.session_state.get('cmp_live')
    if result and result[0]==token:
        show_scores(pic,result[1],{'Gerçek':0,'Sentetik':1}.get(ref),'Harici görüntü · Kullanıcı beyanına göre değerlendirme')
    else:st.image(pic,width=350)


def research():
    st.subheader('İki eğitim kaynağı, 16 test')
    st.caption('Aynı dört yöntem her veri setinde ayrı eğitildi. Tüm testlerde ham karar eşiği 0,5.')
    train=st.radio('Eğitim kümesi',SETS,horizontal=True)
    test=st.radio('Test kümesi',SETS,horizontal=True)
    df=pd.read_csv(ROOT/'tum_testler.csv')
    rows=df[(df.train==train)&(df.test==test)].copy()
    cols={'model':'Model','accuracy':'Doğruluk','precision':'Kesinlik','recall':'Duyarlılık',
          'f1':'F1','fpr':'Yanlış alarm','auc':'ROC-AUC','ap':'AP'}
    for m in list(cols)[1:]:
        rows[m]=rows[m].map(lambda v:(f'{v:.5f}' if m in ('auc','ap') else f'%{v*100:.3f}').replace('.',','))
    st.dataframe(rows[list(cols)].rename(columns=cols),hide_index=True,width='stretch')
    view=st.radio('Grafik',['Hata matrisleri','ROC eğrileri','Genelleme','Eğitim maliyeti'],horizontal=True)
    if view=='Eğitim maliyeti':
        cost=pd.read_csv(ROOT/'maliyet.csv')
        cost['Yaklaşık dakika']=(cost.approx_seconds/60).round(1)
        st.dataframe(cost[cost.train==train][['model','epochs','best','total','trainable','Yaklaşık dakika']].rename(
            columns={'model':'Model','epochs':'Epoch','best':'Seçilen epoch','total':'Toplam parametre','trainable':'Eğitilebilir'}),hide_index=True)
        st.caption('Süre ilk epoch’un 5. adımından son eğitim adımına kadar geçen zamandır. Test seçiminden bağımsızdır.')
    else:
        img=ROOT/'aktarim.png' if view=='Genelleme' else ROOT/train.lower()/(test+('_roc.png' if view.startswith('ROC') else '_matris.png'))
        st.image(str(img),width='stretch')
    st.download_button('16 testin sonuçlarını indir',(ROOT/'tum_testler.csv').read_bytes(),'tum_testler.csv','text/csv')
