"""Learn compact conditional logit corrections after fitting the linear readout.
Sources are selected independently. Each target has its own conditional bias.
The fit uses only training labels and unbiased draws from the DDIM prior.
"""
from pathlib import Path
from functools import lru_cache
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
PAIRS=((10,9),(10,11),(13,6),(13,12),(13,14),(15,16))
assert not set(x for x,_ in PAIRS)&set(x for _,x in PAIRS)

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

@lru_cache(None)
def load():
    doc=json.loads((ROOT/'pairing.json').read_text('utf8'))
    assert doc['model']==sha(ROOT/'run.json')
    return [(a,b,np.asarray(w)) for a,b,w in doc['heads']]

def select(logits,sizes,heads=None):
    groups=np.split(logits,np.cumsum(sizes)[:-1],axis=-1)
    labels=[s.argmax(axis=-1)for s in groups]
    for src,dest,table in load() if heads is None else heads:
        labels[dest]=(groups[dest]+table[labels[src]]).argmax(axis=-1)
    return np.stack(labels,axis=-1)

def prior(net,n,seed):
    x=np.random.default_rng(seed).normal(size=(n,net['D'])).astype(np.float32)
    params={}
    for k in ('1','2','3','C'):
        b=np.asarray(net['B'+k],np.float32).reshape(1 if k=='C' else 12,-1)
        params[k]=(np.asarray(net['W'+k],np.float32).reshape(b.shape[1],-1),b)
    def linear(k,h,t):
        w,b=params[k]
        return h@w.T+b[t]
    out=[]
    for z in np.array_split(x,n//2048):
        for t in range(12):
            h=np.maximum(0,linear('1',z,t))
            h=np.maximum(0,linear('2',h,t))
            z=z*net['A'][t]+linear('3',h,t)*net['B'][t]
        out.append(linear('C',z,0))
    return np.concatenate(out)

def counts(x,y,m,n):
    return np.bincount(n*x+y,minlength=m*n).reshape(m,n).astype(float)

def tv(a,b):
    return float(np.abs(a/a.sum()-b/b.sum()).sum()/2)

def fit(settings=ROOT):
    import torch
    net=json.loads((settings/'run.json').read_text('utf8'))
    stats=json.loads((settings/'train_metrics.json').read_text('utf8'))
    assert stats['sha256']==sha(settings/'run.json')
    with np.load(settings/'trainset.npz',allow_pickle=False) as z:
        y=z['y']
    # Replay the exact split in Trainer.__init__, without loading the RGB tensor.
    gen=torch.Generator().manual_seed(stats['seed'])
    gt=y[torch.randperm(len(y),generator=gen).numpy()[stats['validation']:]]
    assert len(gt)==stats['train']
    sizes=net['sizes']
    scores=np.split(prior(net,49152,711),np.cumsum(sizes)[:-1],axis=-1)
    a,b=32768,40960
    heads=[];diagnostics={}
    for i,j in PAIRS:
        m,n=sizes[i],sizes[j]
        source=scores[i].argmax(1)
        raw=scores[j]
        ref=counts(gt[:,i],gt[:,j],m,n)
        expect=ref/ref.sum(1,keepdims=True)
        strength=raw[:a].std(0).mean()
        def measure(table,start,end):
            col=source[start:end]
            actual=(raw[start:end]+table[col]).argmax(1)
            return tv(counts(col,actual,m,n),ref)
        table=np.zeros((m,n))
        bestcost=measure(table,a,b)
        best=table.copy()
        before=measure(table,b,None)
        for r in range(14):
            chosen=(raw[:a]+table[source[:a]]).argmax(1)
            hist=counts(source[:a],chosen,m,n)
            targets=hist.sum(1,keepdims=True)*expect
            step=(targets-hist)/(targets+hist+7)
            table+=step*(strength*.56/(1+.10*r))
            table-=table.mean(1,keepdims=True)
            np.clip(table,-strength*1.3,strength*1.3,out=table)
            cost=measure(table,a,b)
            if cost<bestcost:bestcost=cost;best=table.copy()
        best=best.round(6)
        after=measure(best,b,None)
        print(i,'->',j,round(before,4),round(after,4))
        heads.append([i,j,best.tolist()])
        diagnostics[f'{i}-{j}']=dict(before=before,after=after)
    doc=dict(model=stats['sha256'],train=len(gt),fit=a,select=b-a,test=49152-b,held_out_tv=diagnostics,heads=heads)
    (settings/'pairing.json').write_text(json.dumps(doc,separators=(',',':'),allow_nan=False),encoding='utf8')

if __name__=='__main__':
    import sys
    fit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)

