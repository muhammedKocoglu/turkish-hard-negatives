import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import torch
import experiment as e
from prepare import norm


class Checks(unittest.TestCase):
    def test_data(self):
        d = e.load(Path('data/split.json'))
        train, test = d['train'], d['test']
        self.assertEqual((len(train),len(test)), (2000,500))
        self.assertEqual(len({norm(r[0]) for r in train+test}), 2500)
        self.assertFalse({r[1] for r in test} & {r[1] for r in train})
        for s in e.C['seeds']:
            for epoch in range(3):
                order = e.order_for(train,s,epoch)
                self.assertEqual(order,e.order_for(train,s,epoch))
                self.assertEqual(sorted(order),list(range(2000)))
                b = e.C['batch']
                for i in range(0,2000,b):
                    self.assertEqual(len({train[j][1] for j in order[i:i+b]}), b)

    def test_metrics(self):
        self.assertEqual(e.metrics([1,5,10,11]),
                         {'Recall@1':.25,'Recall@5':.5,'Recall@10':.75,'MRR@10':.325})

    def test_candidates(self):
        pool = [dict(easy=[3,4],model=[5,6],bm25=[7,8])]*2
        rows = [['a',0],['b',1]]
        self.assertEqual(e.candidates('curriculum',0,[0,1],rows,pool), [0,1,3,4])
        self.assertEqual(e.candidates('curriculum',2,[0,1],rows,pool), [0,1,7,5])

    def test_overlapping_candidates(self):
        b = e.C['batch']
        ids = list(range(b))
        rows = [['q', i] for i in ids]
        pool = [dict.fromkeys(['bm25','model','easy'],list(range(2*b))) for _ in ids]
        for method in e.METHODS[1:]:
            for epoch in range(3):
                self.assertEqual(e.candidates(method,epoch,ids,rows,pool),list(range(2*b)))

    def test_pause_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stop = folder/'stop'
            with patch.object(e,'STOP',stop), patch.object(e,'torch',torch,create=True), \
                 patch.object(e,'embed',side_effect=lambda m,x,q: torch.tensor(x)) as fn:
                model = torch.nn.Identity()
                texts = list(range(36))
                e.save(folder/'docs/0.pt',torch.arange(32))
                stop.touch()
                with self.assertRaises(SystemExit):
                    e.vectors(folder,'docs',model,texts)
                stop.unlink()
                actual = e.vectors(folder,'docs',model,texts)
                self.assertEqual(actual.tolist(),texts)
                self.assertEqual(fn.call_count,1)
                p = folder/'last.pt'
                e.save(p,dict(step=5,cpu=torch.get_rng_state()))
                p.with_suffix('.tmp').write_bytes(b'partial')
                self.assertEqual(e.load(p)['step'],5)


if __name__ == '__main__':
    unittest.main()
