"""Offline candidate retrieval. No order API, credentials or LLM required."""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score

def read(split):
    return json.loads((Path(__file__).parent/'data'/f'{split}.json').read_text())

def fit():
    train = read('train')
    enc = MultiLabelBinarizer()
    labels = enc.fit_transform([r['tools'] for r in train])
    vec = TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    x = vec.fit_transform(r['goal'] for r in train)
    model = OneVsRestClassifier(LogisticRegression(C=10, class_weight='balanced')).fit(x,labels)
    return enc,vec,model,labels.mean(axis=0)

def truth(rows,enc):
    vocab = set(enc.classes_)
    return enc.transform([vocab.intersection(r['tools']) for r in rows])

def metrics(y,p):
    return dict(micro_f1=round(float(f1_score(y,p,average='micro')),4),
                macro_f1=round(float(f1_score(y,p,average='macro')),4),
                exact_sets=int((p==y).all(axis=1).sum()), predicted=int(p.sum()),
                correct=int((p*y).sum()),missed=int((y*(1-p)).sum()))

def main():
    enc,vec,model,freq = fit()
    def scores(rows):
        return model.predict_proba(vec.transform(r['goal'] for r in rows))
    dev = read('dev')
    yd,sd = truth(dev,enc),scores(dev)
    grid = [i/20 for i in range(1,20)]
    threshold = max(grid,key=lambda t:f1_score(yd,sd>=t,average='micro'))
    if len(sys.argv)>1:
        s = scores([{'goal':' '.join(sys.argv[1:])}])[0]
        print("Research rankings only. No action executed. Star marks top one, not approval.")
        for i in np.argsort(-s):
            print('*' if i==s.argmax() else '-', enc.classes_[i],round(s[i],3))
        return
    test = read('test')
    y,s = truth(test,enc),scores(test)
    default = np.zeros_like(y)
    default[:,freq.argmax()] = 1
    single = np.eye(len(freq),dtype=int)[s.argmax(axis=1)]
    p = (s>=threshold).astype(int)
    print('Threshold chosen on dev:',threshold)
    print('Test goals:',len(y),'in-scope labels:',y.sum(),'no matching label:',(y.sum(axis=1)==0).sum())
    for name,out in [('Most frequent',default),('Top one',single),('Dev threshold',p)]:
        print(name,metrics(y,out))
    print('Tool, actual, suggested, correct')
    for name,a,b in zip(enc.classes_,y.T,p.T):
        print(name,a.sum(),b.sum(),(a*b).sum())
    print('False suggestions on out-of-scope goals:',int(p[y.sum(axis=1)==0].any(axis=1).sum()))
    print('Exact train/test goal overlap:',len({r['goal'] for r in read('train')} & {r['goal'] for r in test}))

if __name__=='__main__':
    main()
