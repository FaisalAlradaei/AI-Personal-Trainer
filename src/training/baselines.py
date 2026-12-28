"""Run: python -m src.training.baselines
Classical baselines on per-repetition summary statistics, same subject-grouped folds."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
D='data/processed/'
z=np.load(D+'uiprmd_T60.npz'); sp=json.load(open(D+'splits.json'))
X=z['X']; y=z['y_form']; ye=z['y_ex']; subj=z['subject']
F=np.concatenate([X.min(1),X.max(1),X.mean(1),X.std(1)],1)   # 4 x 24 = 96 features
rows=[]; preds=[]
for k,fold in enumerate(sp['folds']):
    te=np.isin(subj,fold['test']); tr=np.isin(subj,fold['train'])
    sc=StandardScaler().fit(F[tr]); Ftr,Fte=sc.transform(F[tr]),sc.transform(F[te])
    for seed in [0,1,2]:
        for name,clf in [('logreg',LogisticRegression(max_iter=2000,C=1.0,random_state=seed)),
                         ('rf',RandomForestClassifier(n_estimators=300,random_state=seed,n_jobs=2))]:
            clf.fit(Ftr,y[tr]); pr=clf.predict(Fte)
            rows.append(dict(model=name,fold=k,seed=seed,macro_f1=f1_score(y[te],pr,average='macro'),acc=accuracy_score(y[te],pr)))
            for s,t,pp in zip(subj[te],y[te],pr): preds.append(dict(model=name,fold=k,seed=seed,subject=int(s),y=int(t),pred=int(pp)))
r=pd.DataFrame(rows); r.to_csv('results/revision/baselines_runs.csv',index=False)
pd.DataFrame(preds).to_csv('results/revision/baselines_predictions.csv',index=False)
print((100*r.groupby('model')[['macro_f1','acc']].agg(['mean','std'])).round(1))
