import json,random,threading,hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from scipy.special import expit
from detector import OUT,version,crop,open_image,logits,model
from photo_url import MAX,fetch_photo

st.set_page_config(page_title='İz | Fotoğraf analizi',page_icon='🔎',layout='wide')
st.html("""<style>
.block-container{max-width:1150px;padding:3.5rem 2rem 2rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlock"][data-border="true"]{background:white;border-radius:18px}
h1,h2,h3{letter-spacing:-.03em}
.tag{font-size:12px;letter-spacing:.12em;font-weight:700;color:#007869}
.banner{padding:20px 24px;border-radius:18px;background:linear-gradient(106deg,#112e40,#124c52);color:white;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-bottom:5px}
.banner b{font-size:26px;letter-spacing:-1px}.banner small{color:#acf3e0;letter-spacing:.07em}
[data-testid="stImage"] img{border-radius:12px;max-height:480px;object-fit:contain}
.bar{height:13px;background:#dfe9ed;position:relative;margin:14px 0 9px;border-radius:8px}
@media(max-width:650px){.block-container{padding:3.5rem 1rem 2rem}}
</style>""")
pages=['Fotoğraf analizi','Model karşılaştırma','Deney sonuçları']
available=(OUT/'best.pt').is_file() and (OUT/'decision.json').is_file()
page=st.segmented_control('Bölüm',pages,default=pages[0] if available else pages[2],label_visibility='collapsed',width='stretch') or pages[0]
tag='DINOv2 LARGE + LoRA · OPENFAKE 125K' if page==pages[0] else 'CIFAKE  /  OPENFAKE · 8 MODEL'
st.html(f'<div class="banner"><b>İz &nbsp; / &nbsp; {page}</b><small>{tag}</small></div>')
if page!=pages[0]:
    from comparison_ui import compare,research
    try:
        if page==pages[1]: compare()
        else: research()
    except FileNotFoundError:
        st.info('Bu özellik yerel model veya veri dosyalarını gerektirir. Deney sonuçları sekmesinde kayıtlı sonuçları inceleyebilirsiniz.')
    st.caption('Araştırma amaçlı değerlendirme. Model skoru tek başına görüntünün kaynağını kanıtlamaz.')
    st.stop()
modes=['Test arşivi','Fotoğraf yükle','Bağlantıdan al']
if not available:
    st.info('Canlı analiz için yerel OpenFake ağırlıkları ve karar ayarları gerekli. Deney sonuçları sekmesinden yayımlanan ölçümlere ulaşabilirsiniz.')
    st.stop()
mode=st.radio('Fotoğraf kaynağı',modes,horizontal=True,label_visibility='collapsed')
ver=version()
decision=OUT/'decision.json'
if not decision.exists():
    st.info('Doğrulama örnekleriyle karar eşiği hesaplanıyor. Biraz sonra sayfayı yenileyin.')
    st.stop()
cfg=json.loads(decision.read_text())
if cfg['version']!=ver:
    st.error('Model sürümü ile karar ayarları uyuşmuyor.')
    st.stop()
threshold=cfg['threshold']
@st.cache_resource
def engine(v):
    return model(),threading.Lock()

@st.cache_data(show_spinner=False,max_entries=2)
def archive(v,size,temp):
    table=pd.read_parquet('reports/test_10000.parquet',columns=['row_id','path','label','model','hash'])
    table['number']=table.index+1
    records=[]
    for line in (OUT/'test_scores.jsonl').read_bytes().splitlines(keepends=True):
        if line.endswith(b'\n'):
            a=json.loads(line)
            if a['version']!=v: raise ValueError('Model sürümü uyuşmuyor')
            records.append(a)
    if not records: return pd.DataFrame()
    df=table.merge(pd.DataFrame(records),on='row_id',validate='one_to_one')
    df['score']=expit(df.z/temp)
    return df

@st.cache_data(show_spinner=False,max_entries=160)
def thumb(path):
    pic=open_image(Path(path).read_bytes())
    pic.thumbnail((300,180))
    return pic

def choose(number):
    st.session_state.photo=number

def inspect_image(pic,score,row=None):
    fake=score>=threshold
    label='Yapay zekâ üretimi' if fake else 'Gerçek fotoğraf'
    left,right=st.columns([1.25,1],gap='large')
    with left,st.container(border=True):
        preview=pic.copy()
        preview.thumbnail((1150,950))
        st.image(preview,width='stretch')
        st.caption(f'{pic.width} × {pic.height} piksel'+(f'   ·   Test #{row.number:05d}   ·   {row.model}' if row is not None else '   ·   Harici görsel'))
    with right,st.container(border=True):
        st.html('<div class="tag">MODEL TAHMİNİ</div>')
        st.subheader(label)
        if row is not None:
            truth=row.label=='fake'
            st.write('**Veri etiketi**  ·  '+('Yapay zekâ üretimi' if truth else 'Gerçek fotoğraf'))
            if truth==fake: st.success('Doğru tahmin · Etiketle eşleşiyor')
            elif fake: st.error('Yanlış pozitif · Gerçek etiketli fotoğrafı model yapay zekâ üretimi olarak sınıflandırdı.')
            else: st.warning('Yanlış negatif · Yapay zekâ üretimi etiketli görüntüyü model gerçek olarak sınıflandırdı.')
        else: st.caption('Referans etiketi yok. Tahminin doğruluğu bilinmiyor.')
        st.divider()
        st.metric('Yapay zekâ skoru',f'%{100*score:.2f}'.replace('.',','))
        st.html(f'<div class="bar"><div style="width:{100*score}%;background:#008776;border-radius:8px;height:100%"></div><div style="position:absolute;left:{100*threshold}%;width:3px;background:#112e40;height:23px;top:-5px"></div></div>')
        limit=f'{threshold*100:.2f}'.replace('.',',')
        st.caption(f'Siyah çizgi karar eşiğini gösterir. Skor %{limit} ve üzerindeyse model yapay zekâ üretimi der.')
        with st.expander('Model hangi bölgeyi gördü?'):
            st.image(crop(pic),caption='224 × 224 merkez kırpması')
            if row is not None: st.code(row.row_id)

if mode==modes[0]:
    p=OUT/'test_scores.jsonl'
    df=archive(ver,p.stat().st_size,cfg['temperature']) if p.exists() else pd.DataFrame()
    if len(df)<10000:
        st.info(f'Tarama sürüyor · {len(df)} / 10.000 sonuç hazır. Yenilediğinizde yeni sonuçlar eklenir.')
        st.button('Yenile')
    if df.empty: st.stop()
    real=df.label=='real'
    fake=df.score>=threshold
    masks={'Tüm sonuçlar':real|~real,'Yanlış pozitif · Gerçek → Yapay zekâ':real&fake,
           'Yanlış negatif · Yapay zekâ → Gerçek':~real&~fake,'Doğru tahminler':real!=fake,
           'Gerçek etiketliler':real,'Yapay zekâ etiketliler':~real}
    with st.container(border=True):
        a,b,c=st.columns([1.45,1,1.1])
        choice=a.selectbox('Sonuç filtresi',list(masks),key='filter')
        options=df[masks[choice]]
        source=b.selectbox('Kaynak veya üretici',['Tümü']+sorted(options.model.unique()),key='source_'+choice)
        if source!='Tümü': options=options[options.model==source]
        if options.empty:
            st.info('Bu filtrede örnek yok.')
            st.stop()
        ids=options.number.tolist()
        if st.session_state.get('photo') not in ids: st.session_state.photo=ids[0]
        def move(d):
            idx=ids.index(st.session_state.photo)
            st.session_state.photo=ids[(idx+d)%len(ids)] if d else random.choice(ids)
        num=c.selectbox(f'Test fotoğrafı · {len(ids)} sonuç',ids,format_func=lambda n:f'Fotoğraf #{n:05d}',key='photo')
        a,b,c=st.columns(3)
        a.button('← Önceki',on_click=move,args=(-1,),width='stretch')
        b.button('Rastgele',on_click=move,args=(0,),width='stretch')
        c.button('Sonraki →',on_click=move,args=(1,),width='stretch')
        if st.toggle('Küçük resimlerden seç'):
            pages=(len(ids)+7)//8
            page=st.number_input(f'Galeri sayfası · {pages} sayfa',1,pages,1,key=f'pg_{choice}_{source}')
            for offset in range((page-1)*8,page*8,4):
                for col,r in zip(st.columns(4),options.iloc[offset:offset+4].itertuples()):
                    col.image(thumb(r.path))
                    col.button(f'#{r.number:05d} seç',key=f't_{r.number}',on_click=choose,args=(r.number,),width='stretch')
    row=options[options.number==num].iloc[0]
    raw=Path(row.path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['hash']:
        st.error('Görsel değişmiş. Kayıtlı tahmin gösterilemiyor.')
        st.stop()
    inspect_image(open_image(raw),row.score,row)
    with st.expander('Test arşivindeki hatalar ve performans'):
        if len(df)==10000:
            a,b,c=st.columns(3)
            for col,name,rate in [(a,'Doğruluk',(real!=fake).mean()),(b,'Yanlış pozitif oranı',fake[real].mean()),(c,'Yanlış negatif oranı',(~fake[~real]).mean())]:
                col.metric(name,f'%{rate*100:.2f}'.replace('.',','))
        st.write(f'Gerçek etiketli {real.sum()} görüntünün {(real&fake).sum()} tanesi yanlış pozitif. Yapay zekâ etiketli {(~real).sum()} görüntünün {((~real)&(~fake)).sum()} tanesi yanlış negatif.')
        st.dataframe(pd.DataFrame({'Model gerçek dedi':[(real&~fake).sum(),(~real&~fake).sum()],'Model yapay zekâ dedi':[(real&fake).sum(),(~real&fake).sum()]},index=['Gerçek etiketli','Yapay zekâ etiketli']))
else:
    raw=None
    if mode==modes[1]:
        f=st.file_uploader('Fotoğraf seçin',type=['jpg','jpeg','png','webp'],max_upload_size=15)
        if f: raw=f.getvalue()
    else:
        with st.form('url'):
            url=st.text_input('Doğrudan görsel bağlantısı',placeholder='https://ornek.org/fotograf.jpg')
            submit=st.form_submit_button('Görseli getir ve analiz et',type='primary')
        if submit:
            try:
                with st.spinner('Görsel alınıyor…'): raw=fetch_photo(url)
            except Exception:
                st.error('Görsel alınamadı. Herkese açık, doğrudan bir HTTPS bağlantısı girin veya dosyayı yükleyin.')
    st.caption('JPG, PNG veya WebP · En fazla 15 MB ve 25 megapiksel · Tek kare')
    if raw is not None:
        try:
            if len(raw)>MAX: raise ValueError
            pic=open_image(raw,external=True)
        except Exception:
            st.error('Görsel açılamadı. Dosya biçimini ve boyutunu kontrol edin.')
            st.stop()
        with st.spinner('Fotoğraf analiz ediliyor…'):
            net,lock=engine(ver)
            with lock: score=float(expit(logits(net,[crop(pic)])[0]/cfg['temperature']))
        inspect_image(pic,score)
with st.expander('Bu skor nasıl hesaplanıyor?'):
    st.write('125.000 görüntüyle eğitilen model, fotoğrafın merkezindeki 224 × 224 piksellik kırpmayı inceler. Sıcaklık ölçekleme için 2.000 doğrulama örneği kullanıldı. Karar eşiği ayrı 2.000 doğrulama örneğinde, gerçek etiketli fotoğraflarda en çok %5 yanlış alarmla en çok sentetik görüntüyü yakalayacak şekilde seçildi.')
    st.caption('Test arşivi farklı üreticiler ve fotoğraf kaynakları içerir. Hata oranı bu nedenle değişebilir. Gerçek etiketi fotoğrafın hiç düzenlenmediğini garanti etmez.')
st.divider()
st.caption('OpenFake v2.1 · Araştırma amaçlı yerel analiz. Skor tek başına görüntünün kaynağını kanıtlamaz. Yüklenen görseller diske kaydedilmez.')
