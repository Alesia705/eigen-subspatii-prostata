"""Demonstrație pe leziuni ale setului public, NU diagnostic medical."""
import argparse
import numpy as np
from main import ROOT, OUT, load_data, score_subspaces, class_dist, label

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--id', help='ID al unei leziuni din partiția de test')
p.add_argument('--list', action='store_true',help='Listează ID-urile de test')
a=p.parse_args()
X,y,g,ids=load_data()
with np.load(OUT/'model.npz') as m:
    k=int(m['k']); gamma=float(m['gamma']); te=m['test_indices']
    model=[(m['mu0'],m['V0'],None),(m['mu1'],m['V1'],None)]
if a.list:
    print('\n'.join(ids[te])); raise SystemExit
if a.id:
    matches=te[ids[te]==a.id]
    if len(matches)!=1: p.error('ID inexistent în test. Folosiți --list.')
    indices=matches
else:
    indices=te[:10]
print('Demonstrație didactică; nu reprezintă un diagnostic medical.')
for i in indices:
    x=X[i:i+1]; d0=class_dist(x,model[0],k,gamma)[0]; d1=class_dist(x,model[1],k,gamma)[0]; pred=int(d0>d1)
    print(f'{ids[i]} | D0={d0:.3f} D1={d1:.3f} | PREZIS: {label(pred)} | referință: {label(y[i])}')
