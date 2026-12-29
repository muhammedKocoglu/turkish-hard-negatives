"""Paired percentile bootstrap by test paragraph, conditional on the three seeds."""
import csv
import json
from pathlib import Path
import numpy as np

data = json.loads(Path('data/split.json').read_text())
seeds = json.loads(Path('config.json').read_text())['seeds']
groups, ids, sizes = np.unique([r[1] for r in data['test']],return_inverse=True,return_counts=True)
def read(method):
    r = np.array([json.loads(Path(f'runs/{method}-{s}/ranks.json').read_text()) for s in seeds])
    assert r.shape == (3, len(ids)) and (r>0).all()
    return np.stack([r<=1,r<=5,r<=10,(r<=10)/r],axis=-1).mean(axis=0)
methods = ['base','inbatch','bm25','model','curriculum']
metrics = [read(m) for m in methods]
pairs = [(i,j) for j in (0,1) for i in range(j+1,len(methods))]
diff = np.column_stack([metrics[i]-metrics[j] for i,j in pairs])*100
totals = np.zeros((len(groups),diff.shape[1]))
np.add.at(totals,ids,diff)
rng = np.random.default_rng(2026)
results = []
for _ in range(50):
    weights = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=1000)
    results.append((weights @ totals)/(weights @ sizes)[:,None])
limits = np.quantile(np.vstack(results),[.025,.975],axis=0)
print(len(groups),len(ids))
with open('belirsizlik.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['yöntem','referans','ölçüt','fark_puan','alt_95','üst_95'])
    for idx,(i,j) in enumerate(pairs):
        for l,k in enumerate(['Recall@1','Recall@5','Recall@10','MRR@10']):
            col=4*idx+l
            row=[methods[i],methods[j],k,*[round(x,4) for x in [diff[:,col].mean(),*limits[:,col]]]]
            w.writerow(row)
            print(*row)
