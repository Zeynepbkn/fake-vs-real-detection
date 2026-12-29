"""Add 25k examples and run a separate 3-epoch comparison."""
import msvcrt,subprocess,sys
from prepare import db,prepare,reports,pq,Counter,hashlib

def ids(role):
    return [r[0] for r in db.execute("SELECT hash FROM samples WHERE role=? ORDER BY row_id",(role,))]

def main():
    old=set(pq.read_table(reports/'train_100000.parquet',columns=['hash']).column(0).to_pylist())
    val=ids('select')
    original=[r[0] for r in db.execute("SELECT hash FROM samples WHERE role='train' AND stage<=100000 ORDER BY row_id")]
    assert len(old)==100000 and set(original)==old and len(val)==6000
    assert hashlib.sha256(''.join(original+val).encode()).hexdigest()=='d6fd965093c33657558c0adc2e16cf57fecdf5f611ef5fd44b8cce110e650e08'
    print('Verified original train and selection sets. Preparing 125000.',flush=True)
    prepare('train',125000)
    new=set(ids('train'))
    assert old<new and len(new)==125000 and ids('select')==val
    assert not new.intersection(ids('test')+val+ids('threshold')+ids('calibrate'))
    labels=Counter(r[0] for r in db.execute("SELECT label FROM samples WHERE stage=125000 AND role='train'"))
    assert labels=={'real':12500,'fake':12500}
    print('New rows',labels,'starting training',flush=True)
    subprocess.run([sys.executable,'-u','final_train.py','--125k'],check=True)

if __name__=='__main__':
    with (reports/'extend.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
