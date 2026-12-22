import unittest
from route import read, fit, truth, metrics
import numpy as np

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc,cls.vec,cls.model,_ = fit()

    def test_splits(self):
        splits = [read(s) for s in ('train','dev','test')]
        self.assertEqual(list(map(len,splits)),[500,20,115])
        self.assertTrue({r['goal'] for r in splits[0]}.isdisjoint(r['goal'] for r in splits[2]))

    def test_duplicate_and_unknown(self):
        a = self.enc.classes_[0]
        y = truth([{'tools':[a,a,'lookup']},{'tools':['lookup']}],self.enc)
        self.assertEqual(y.sum(axis=1).tolist(),[1,0])

    def test_input(self):
        self.assertEqual(self.model.predict_proba(self.vec.transform(['return my purchase'])).shape,(1,6))

    def test_metric(self):
        actual = np.array([[1,0],[1,1]])
        self.assertEqual(metrics(actual,np.array([[1,0],[0,1]]))['micro_f1'],0.8)

    def test_negative_cases_retained(self):
        self.assertEqual(int((truth(read('test'),self.enc).sum(axis=1)==0).sum()),12)
