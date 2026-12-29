from streamlit.testing.v1 import AppTest
from pathlib import Path
import pandas as pd

def check(app):
    assert not app.exception,[e.message for e in app.exception]

a=AppTest.from_file('app.py',default_timeout=240).run()
a.segmented_control[0].set_value('Model karşılaştırma').run()
for test in ('OpenFake','CIFAKE'):
    a.radio[0].set_value(test).run()
    check(a)
    assert len(a.dataframe[0].value)==8
    a.selectbox[0].set_value('Modeller ayrışıyor').run()
    a.button(key='cmpSonraki →').click().run()
    check(a)
    assert len(set(a.dataframe[0].value.Karar))==2
    print(test,'OK')
    if test=='OpenFake':
        a.button[0].click().run()
        check(a)
        assert a.selectbox[3].value==9
        assert a.dataframe[0].value.Karar.tolist()==['Gerçek']*4+['Sentetik']*4
a.segmented_control[0].set_value('Deney sonuçları').run()
for v in a.radio[2].options:
    a.radio[2].set_value(v).run()
    check(a)
    assert len(a.dataframe[0].value)==4
print('Graphs OK')
a.segmented_control[0].set_value('Model karşılaştırma').run()
a.radio[0].set_value('Fotoğraf yükle').run()
raw=Path(pd.read_parquet('reports/test_10000.parquet').iloc[7].path).read_bytes()
a.file_uploader[0].upload('sample.jpg',raw,'image/jpeg').run()
a.button[0].click().run()
check(a)
assert len(a.dataframe[0].value)==8 and set(a.dataframe[0].value['Sonuç'])=={'—'}
a.radio[1].set_value('Gerçek').run()
check(a)
assert '—' not in set(a.dataframe[0].value['Sonuç'])
print('Live OK',len(a.dataframe[0].value))
a.radio[0].set_value('Bağlantıdan al').run()
a.text_input[0].set_value('https://127.0.0.1/example.jpg')
a.button[0].click().run()
check(a)
assert a.error
print('URL validation OK')
