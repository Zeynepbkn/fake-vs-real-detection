"""Local smoke tests after detector.py has indexed test examples."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
from photo_url import fetch_photo
import pyarrow.parquet as pq

def check(at):
    assert not at.exception,[e.message for e in at.exception]

def smoke():
    for url in ['http://example.org/a.jpg','https://127.0.0.1/a','https://[::1]/','https://169.254.169.254/']:
        try: fetch_photo(url)
        except ValueError: pass
        else: raise AssertionError('invalid URL accepted')
    at=AppTest.from_file('app.py',default_timeout=120).run()
    check(at)
    assert len(at.selectbox)==3
    choices=[v.rsplit(' (',1)[0] for v in at.selectbox[0].options]
    at.selectbox[0].set_value(choices[1]).run()
    check(at)
    assert 'pozitif' in at.error[0].value
    print('False positive filter OK')
    at.toggle[0].set_value(True).run()
    check(at)
    at.button[-1].click().run()
    check(at)
    assert 'pozitif' in at.error[0].value
    print('Gallery OK')
    at.selectbox[0].set_value(choices[2]).run()
    check(at)
    assert 'negatif' in at.warning[0].value
    print('False negative filter OK')
    at.selectbox[0].set_value(choices[0]).run()
    check(at)
    at.selectbox[2].set_value(1).run()
    check(at)
    value=at.metric[0].value
    at.radio[0].set_value(at.radio[0].options[1]).run()
    check(at)
    first=pq.read_table('reports/test_10000.parquet',columns=['path']).column(0)[0].as_py()
    at.file_uploader[0].upload('sample.jpg',Path(first).read_bytes(),'image/jpeg').run()
    check(at)
    print('Indexed and uploaded',value,at.metric[0].value)
    assert value==at.metric[0].value
    at.file_uploader[0].clear().run()
    at.file_uploader[0].upload('bad.jpg',b'invalid','image/jpeg').run()
    check(at)
    assert at.error
    at.radio[0].set_value(at.radio[0].options[2]).run()
    check(at)
    at.text_input[0].set_value('https://127.0.0.1/example.jpg')
    at.button[0].click().run()
    check(at)
    assert at.error
    print('Invalid input handling OK')

if __name__=='__main__': smoke()
