"""Rebuild scores, check checkpoints and reproduce selection on CPU."""
import csv
import math
import statistics
import sys
from pathlib import Path

import torch
import numpy as np
import phase2 as p
from phase2 import R,G,SEEDS,P,load
from split2 import make
from prepare import norm

torch.set_num_threads(1)
p.e.torch=torch
data=load(R/'split.json')
labels=['Recall@1','Recall@5','Recall@10','MRR@10']


def export(path,records):
    with (R/path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def read_chunks(folder,length):
    x=torch.cat([load(folder/f'{j}.pt') for j in range(0,length,32)])
    assert x.shape==(length,768) and torch.allclose(x.norm(dim=1),torch.ones(length),atol=1e-5)
    return x


def verify_eval(folder,test=False):
    shift=data['nv']-data['n'] if test else 0
    qs=data['test' if test else 'val']
    n=len(data['docs'])-shift if test else data['nv']
    d=read_chunks(folder/'docs',n)
    q=read_chunks(folder/'questions',500)
    scores=q@d.T
    gold=torch.tensor([r[1]-shift for r in qs])[:,None]
    truth=scores.gather(1,gold)
    r=((scores>truth)|((scores==truth)&(torch.arange(n)<gold))).sum(1).numpy()+1
    assert r.tolist()==load(folder/'ranks.json'),folder
    vals=np.stack([r==1,r<=5,r<=10,(r<=10)/r],axis=1)
    rec=load(folder/'result.json')
    assert np.allclose([rec[k] for k in labels],vals.mean(0),atol=1e-10,rtol=0),folder
    return rec,vals


def check_fit(name,seed,params):
    n,lr,rank,epochs=params
    folder=p.directory(name,seed)
    state=load(folder/'last.pt')
    per=math.ceil(n/16)
    assert state['step']==per*epochs and state['opt']['param_groups'][0]['lr']==lr,folder
    assert len(state['weights'])==88
    assert len(list((folder/'steps').glob('*.json')))==epochs*per
    entries=[]
    for epoch in range(1,epochs+1):
        ep=folder/f'epoch-{epoch}'
        adapter=load(ep/'adapter.pt')
        assert adapter.keys()==state['weights'].keys()
        for k,v in adapter.items():
            assert rank in v.shape and torch.isfinite(v).all()
            if epoch==epochs: assert torch.equal(v,state['weights'][k])
        logs=[load(folder/'steps'/f'{step}.json') for step in range((epoch-1)*per+1,epoch*per+1)]
        assert all(math.isfinite(l['loss']) and l['epoch']==epoch and l['step']==i+1+(epoch-1)*per
                   for i,l in enumerate(logs))
        assert sum(l['size'] for l in logs)==n
        m,_=verify_eval(ep)
        entries.append(dict(trial=name,seed=seed,epoch=epoch,n=n,lr=lr,rank=rank,
                      loss=statistics.mean(l['loss'] for l in logs),flagged=sum(l['flagged'] for l in logs),
                      pairs=sum(l['pairs'] for l in logs),**m))
    return entries


def check_groups(n):
    rows=data['train'][:n]
    pool=load(R/f'pool-{n}.json')
    assert len(pool)==n
    nd=data['n0'] if n==2000 else data['n']
    docs=[norm(t) for t in data['docs'][:nd]]
    source=Path('runs/base-42') if n==2000 else R/'mine-5000'
    dv=read_chunks(source/'docs',1228 if n==2000 else nd)[:nd]
    qv=read_chunks(source/'queries',n)
    from rank_bm25 import BM25Okapi
    bm=BM25Okapi([t.split() for t in docs])
    for i,(q,pos,answers) in enumerate(rows):
        sim=(dv@qv[i]).tolist()
        limit=min(0.90,sim[pos]-0.03)
        valid=[j for j in range(nd) if j!=pos and sim[j]<limit and not any(a in docs[j] for a in answers)]
        score=bm.get_scores(norm(q).split())
        assert sorted(valid,key=score.__getitem__,reverse=True)[:32]==pool[i]['bm25']
        assert len(set(pool[i]['random']))==32 and set(pool[i]['random'])<=set(valid)
    for s in SEEDS:
        for epoch in range(3):
            ids=p.e.order_for(rows,s,epoch)
            assert sorted(ids)==list(range(n))
            for j in range(0,n,16):
                idx=ids[j:j+16]
                for method in ['bm25',*P['controls']]:
                    candidates=p.candidates(method,idx,rows,pool)
                    size=len(idx)
                    expected={'half':size+size//2,'inbatch':size}.get(method,2*size)
                    assert len(set(candidates))==len(candidates)==expected and max(candidates)<nd
                    assert candidates[:size]==[rows[t][1] for t in idx]


def bootstrap(values,winner):
    # Average across seeds first. Resample whole paragraphs, paired across systems.
    _,groups,counts=np.unique([r[1] for r in data['test']],return_inverse=True,return_counts=True)
    comparisons=[(winner,ref) for ref in values if ref!=winner]+[('random','inbatch'),('mask','base')]
    differences=np.column_stack([values[m]-values[ref] for m,ref in comparisons])*100
    sums=np.zeros((len(counts),differences.shape[1]))
    np.add.at(sums,groups,differences)
    rng=np.random.default_rng(20261220)
    samples=[]
    for _ in range(50):
        weights=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=1000)
        samples.append((weights@sums)/(weights@counts)[:,None])
    ci=np.quantile(np.vstack(samples),[.025,.975],axis=0)
    table=[]
    for i,(m,ref) in enumerate(comparisons):
        for k,label in enumerate(labels):
            c=i*4+k
            table.append(dict(method=m,reference=ref,metric=label,delta=differences[:,c].mean(),
                              lower=ci[0,c],upper=ci[1,c]))
    export('farklar.csv',table)


def main():
    assert __debug__
    p.check()
    assert data==make()
    old=load(Path('data/split.json'))
    assert data['train'][:2000]==old['train']
    assert set(norm(r[0]) for r in data['val']+data['test']).isdisjoint(
        norm(r[0]) for r in old['train']+old['test'])
    print('Veri ayrımı doğrulandı.')
    verify_eval(R/'base-val')
    for n in [2000,5000]:
        check_groups(n)
        print('Adaylar doğrulandı',n)
    grid=[]
    for name,params in G.items():
        if name!='D4':grid.extend(check_fit(name,42,params))
    decision=load(R/'choice.json')
    assert decision['scores']=={name:load(p.valdir(name,42)/'result.json') for name in G}
    winner=max(P['eligible'],key=lambda name:tuple(decision['scores'][name][k] for k in ['MRR@10','Recall@1']))
    assert decision['winner']==winner
    print('Tarama doğrulandı',winner)
    export('tarama.csv',grid)
    if '--tarama' in sys.argv:return
    for seed in SEEDS:
        if seed!=42: grid.extend(check_fit(winner,seed,G[winner]))
        for method in P['controls']:grid.extend(check_fit(method,seed,G[winner]))
    export('dogrulama.csv',grid)
    report=load(R/'summary.json')
    records=[]
    means={}
    for name in ['base','D0',winner,*P['controls']]:
        vals=[]
        for s in SEEDS:
            result,v=verify_eval(R/'test'/f'{name}-{s}',True)
            records.append(dict(method=name,seed=s,**result))
            vals.append(v)
        means[name]=np.mean(vals,axis=0)
        for k in labels:
            seq=[row[k] for row in records if row['method']==name]
            assert [statistics.mean(seq),statistics.stdev(seq)]==report[name][k]
    export('sonuclar.csv',records)
    bootstrap(means,winner)
    print('21 test ölçümü doğrulandı. Güncelleme sayısı',sum(math.ceil(x['n']/16) for x in grid))
    print('Doğrulama ölçümleri (temel dahil)',len(grid)+1)


if __name__=='__main__':main()
