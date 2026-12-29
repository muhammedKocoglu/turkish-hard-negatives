"""Verify recorded experiments against vectors, selected negatives and protocol."""
import csv
import json
import math
import statistics
from pathlib import Path

import torch
from rank_bm25 import BM25Okapi

import experiment as e
from prepare import norm

e.torch = torch
torch.set_num_threads(2)
DATA = e.load(Path('data/split.json'))
BASE = e.directory('base', 42)
KEYS = ['Recall@1','Recall@5','Recall@10','MRR@10']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vectors(folder, name, n):
    chunks = [e.load(folder/name/f'{k}.pt') for k in range(0,n,32)]
    v = torch.cat(chunks)
    require(v.shape == (n,768) and torch.isfinite(v).all() and
            torch.allclose(v.norm(dim=1),torch.ones(n),atol=1e-5), (folder,name))
    return v


def check_pool():
    train = DATA['train']
    n = DATA['n']
    docs = vectors(BASE,'docs',len(DATA['docs']))[:n]
    queries = vectors(BASE,'queries',len(train))
    normalized = [norm(d) for d in DATA['docs'][:n]]
    pool = e.load(BASE/'pool.json')
    require(len(pool) == len(train),'pool')
    bm = BM25Okapi([d.split() for d in normalized])
    for i,(q,pos,answers) in enumerate(train):
        sim = (docs @ queries[i]).tolist()
        lexical = bm.get_scores(norm(q).split())
        valid = [j for j in range(n) if j != pos and sim[j] < e.C['similarity_limit']
                 and sim[j] < sim[pos] - e.C['margin'] and
                 not any(a in normalized[j] for a in answers)]
        for kind, score, descending in [('model',sim,True),('bm25',lexical,True),('easy',sim,False)]:
            expected = sorted(valid,key=score.__getitem__,reverse=descending)[:2*e.C['batch']]
            require(pool[i][kind] == expected, (kind,i))
    b = e.C['batch']
    for seed in e.C['seeds']:
        for epoch in range(e.C['epochs']):
            order = e.order_for(train,seed,epoch)
            require(sorted(order)==list(range(len(train))), 'order')
            for i in range(0,len(train),b):
                idx = order[i:i+b]
                for method in e.METHODS:
                    ids = e.candidates(method,epoch,idx,train,pool)
                    require(len(set(ids)) == len(ids) == (b if method=='inbatch' else 2*b),
                            (method,seed,epoch,i))
                    require(ids[:b] == [train[j][1] for j in idx] and max(ids)<n, 'leak')
    print('Negatif adayları ve tüm eğitim grupları doğrulandı.')


def check_job(method,seed):
    folder = e.directory(method,seed)
    if method != 'base':
        checkpoint = e.load(folder/'last.pt')
        steps = e.C['epochs']*len(DATA['train'])//(e.C['batch']*e.C['accumulate'])
        require(checkpoint['step']==steps and len(checkpoint['weights'])==88, folder)
        require(all(torch.isfinite(t).all() for t in checkpoint['weights'].values()),folder)
        for step in range(1,steps+1):
            record = e.load(folder/'steps'/f'{step}.json')
            require(record['adım']==step and math.isfinite(record['loss']), (folder,step))
    docs = vectors(folder,'docs',len(DATA['docs']))
    tests = DATA['test']
    scores = vectors(folder,'test',len(tests)) @ docs.T
    # Rank by counting larger scores, using smaller document IDs to break ties.
    gold = torch.tensor([q[1] for q in tests])[:,None]
    target = scores.gather(1,gold)
    outrank = (scores>target) | ((scores==target) & (torch.arange(len(docs))<gold))
    ranks = (1+outrank.sum(1)).tolist()
    require(ranks==e.load(folder/'ranks.json'),folder)
    results = e.load(folder/'result.json')
    values = [sum(r<=k for r in ranks)/len(ranks) for k in [1,5,10]]
    values.append(sum(1/r for r in ranks if r<=10)/len(ranks))
    require(all(math.isclose(results[k],v,abs_tol=1e-10) for k,v in zip(KEYS,values)),folder)
    print(folder,results)
    return results


def main():
    train,test = DATA['train'],DATA['test']
    require(len(train)>=2000 and len(test)>=500,'size')
    require(len({norm(r[0]) for r in train+test})==len(train)+len(test),'duplicate')
    require(max(r[1] for r in train)<DATA['n']<=min(r[1] for r in test),'overlap')
    if (BASE/'pool.json').exists():
        check_pool()
    completed = {(m,s):check_job(m,s) for m,s in e.JOBS if (e.directory(m,s)/'result.json').exists()}
    print(f'{len(completed)}/{len(e.JOBS)}')
    if len(completed)!=len(e.JOBS) or not (e.ROOT/'summary.json').exists():
        raise SystemExit('Deneyler sürüyor. Nihai rapor üretilmedi.')
    summary = e.load(e.ROOT/'summary.json')
    for method in ['base']+e.METHODS:
        for k in KEYS:
            vals = [completed[method,s][k] for s in e.C['seeds']]
            require(len(vals)==3 and summary[method][k]==dict(mean=statistics.mean(vals),
                    std=statistics.stdev(vals)),(method,k))
    with open('sonuclar.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['yöntem','seed',*KEYS])
        for (m,s),results in completed.items():
            writer.writerow([m,s,*[results[k] for k in KEYS]])
    print('Üç tekrarın ortalamaları ve örnek standart sapmaları doğrulandı.')


if __name__=='__main__':
    main()
