from fetch import *
import psutil,sys
from prepare import prepare,db, reports
def main():
    if len(sys.argv)>1:
        pid=int(sys.argv[1])
        if psutil.pid_exists(pid):
            print('Waiting for first shard and model',pid)
            psutil.Process(pid).wait()
    prepare('train',1000)
    model()
    from train import fit
    fit(1000,'B')
    prepare('train',10000)
    prepare('validation',10000)
    prepare('test',10000)
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def best(rows): return max(rows,key=lambda row:row['auc'])
    a,b,c=[best(fit(10000,k)) for k in 'ABC']
    kind=best([b,c])['kind']
    rows=[]
    for n in [10000,25000,50000,100000]:
        prepare('train',n)
        rows.append(best(fit(n,kind)))
        with open(reports/'learning_curve.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for key,ax in zip(['auc','ap','fpr'],axes):
            ax.plot([r['n'] for r in rows],[r[key] for r in rows],'o-',color='#008780')
            ax.set(xlabel='N',title=key.upper())
            ax.grid(alpha=.2)
        fig.savefig(reports/'learning_curve.png',dpi=150)
        plt.close(fig)
    print('Curve complete, test still locked',best(rows))

if __name__=='__main__':
    import msvcrt
    with open(root/'run.lock','a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
