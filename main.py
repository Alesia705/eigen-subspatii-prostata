"""Proiect didactic: subspatii PCA de clasa pentru leziuni prostatice ADC.
Datele sunt din sursa atribuita in DATA.md. Nu este dispozitiv de diagnostic.
"""
from pathlib import Path
import argparse, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'rezultate'
SIZE = 64
KS = (2, 4, 8, 12, 20)
GAMMAS = (0., .25, 1., 4.)
SEED = 73


def load_data():
    with np.load(ROOT/'date/leziuni.npz', allow_pickle=False) as d:
        X = d['adc'].reshape(-1, SIZE*SIZE).astype(np.float64)/255
        y = (d['gleason'] > 0).astype(int)
        return X, y, d['pacient'], d['id']


def fit_pca(X, kmax):
    mu = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X-mu, full_matrices=False)
    if np.count_nonzero(s > s[0]*1e-12) < kmax:
        raise ValueError('Rang insuficient pentru kmax')
    return mu, Vt[:kmax].T, s


def group_folds(X, y, groups, n, seed):
    yield from StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(X, y, groups)


def fit_classes(X, y):
    return [fit_pca(X[y == c], max(KS)) for c in (0, 1)]


def class_dist(X, pca, k, gamma):
    mu, V, _ = pca
    phi = X - mu
    z = phi @ V[:, :k]
    energy = np.sum(phi**2, axis=1)
    # min_a ||phi - Va||² + gamma ||a||², cu a=z/(1+gamma)
    return np.maximum(energy - np.sum(z*z, axis=1)/(1+gamma), 0)


def score_subspaces(X, model, k, gamma):
    return class_dist(X, model[0], k, gamma) - class_dist(X, model[1], k, gamma)


def fit_global(X, y):
    mu, V, s = fit_pca(X, max(KS))
    z = (X-mu) @ V
    centers = np.stack([z[y == c].mean(axis=0) for c in (0,1)])
    return mu, V, s, centers


def score_centroid(X, model, k):
    mu, V, _, centers = model
    z = (X-mu) @ V[:, :k]
    d0 = np.sum((z-centers[0,:k])**2, axis=1)
    d1 = np.sum((z-centers[1,:k])**2, axis=1)
    return d0-d1


def center_intensity(X):
    a = X.reshape(-1, SIZE, SIZE)
    return a[:, 24:40, 24:40].mean(axis=(1,2))


def baseline_fit(X, y):
    a = center_intensity(X)
    a0, a1 = a[y==0].mean(), a[y==1].mean()
    return (a0+a1)/2, 1 if a0 >= a1 else -1


def baseline_score(X, model):
    threshold, sign = model
    return sign*(threshold-center_intensity(X))


def stats(y, scores):
    yp = (scores > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0,1]).ravel()
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), accuracy=float((tn+tp)/len(y)),
                sensitivity=float(tp/(tp+fn)), specificity=float(tn/(tn+fp)),
                balanced=float(balanced_accuracy_score(y,yp)), auc=float(roc_auc_score(y,scores)))


def tune(X,y,g):
    sub = {(k, ga): [] for k in KS for ga in GAMMAS}
    glob = {k: [] for k in KS}
    base=[]
    for tr, va in group_folds(X,y,g,4,SEED+1):
        assert not set(g[tr]) & set(g[va])
        cl=fit_classes(X[tr],y[tr]); gc=fit_global(X[tr],y[tr]); b=baseline_fit(X[tr],y[tr])
        base.append(stats(y[va],baseline_score(X[va],b)))
        for (k,ga), vals in sub.items(): vals.append(stats(y[va],score_subspaces(X[va],cl,k,ga)))
        for k, vals in glob.items(): vals.append(stats(y[va],score_centroid(X[va],gc,k)))
    # maximize mean balanced accuracy; ties: AUC, smaller k, smaller gamma
    def means(vals): return {a:float(np.mean([m[a] for m in vals])) for a in ('balanced','auc')}
    sb=[dict(k=k,gamma=ga,**means(v)) for (k,ga),v in sub.items()]
    gb=[dict(k=k,**means(v)) for k,v in glob.items()]
    best=max(sb,key=lambda a:(a['balanced'],a['auc'],-a['k'],-a['gamma']))
    bestg=max(gb,key=lambda a:(a['balanced'],a['auc'],-a['k']))
    return best,bestg,sb,gb,means(base)


def label(c): return 'Malign' if c else 'Benign*'


def make_figures(X,y,ids,tr,te,cl,k,ga,all_scores,sb,gb):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':145})
    blue='#21627e'; orange='#b46a38'
    # Diverse, deterministic examples: first two in each class and means.
    fig,ax=plt.subplots(2,3,figsize=(7.1,4.35))
    for c in (0,1):
        ix=tr[y[tr]==c][:2]
        for j,i in enumerate(ix):
            ax[c,j].imshow(X[i].reshape(SIZE,SIZE),cmap='gray',vmin=0,vmax=1)
            ax[c,j].set_title(f'{label(c)} • {ids[i].replace("ProstateX-", "PX-")}',fontsize=9)
        ax[c,2].imshow(cl[c][0].reshape(SIZE,SIZE),cmap='gray',vmin=0,vmax=1)
        ax[c,2].set_title('Media '+label(c).lower())
    for a in ax.flat: a.axis('off')
    fig.tight_layout(pad=1); fig.savefig(OUT/'01_date.png',bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(2,5,figsize=(8,3.55))
    for c in (0,1):
        V=cl[c][1]; lim=np.max(np.abs(V[:,:4]));
        ax[c,0].imshow(cl[c][0].reshape(SIZE,SIZE),cmap='gray',vmin=0,vmax=1);ax[c,0].set_title(label(c)+' • medie')
        for j in range(4):
            ax[c,j+1].imshow(V[:,j].reshape(SIZE,SIZE),cmap='gray',vmin=-lim,vmax=lim)
            ax[c,j+1].set_title(f'v{j+1}')
    for a in ax.flat: a.axis('off')
    fig.tight_layout(pad=.7);fig.savefig(OUT/'02_baze.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8.6,3.1))
    for c,color in [(0,blue),(1,orange)]:
        s=cl[c][2]; e=np.cumsum(s*s)/np.sum(s*s)
        ax[0].plot(np.arange(1,41),e[:40]*100,label=label(c),color=color,lw=2)
    ax[0].axvline(k,ls='--',color='gray',lw=1);ax[0].set(xlabel='Componente k',ylabel='Varianță explicată (%)',ylim=(0,100));ax[0].legend(frameon=False)
    for gam in GAMMAS:
        ax[1].plot(KS,[100*a['balanced'] for a in sb if a['gamma']==gam],'-o',label=f'γ={gam:g}',ms=4)
    ax[1].plot(KS,[100*a['balanced'] for a in gb],':s',color='black',label='Centroid',ms=4)
    ax[1].set(xlabel='Componente k',ylabel='Acuratețe echilibrată CV (%)');ax[1].legend(frameon=False,fontsize=8,ncol=2)
    fig.tight_layout();fig.savefig(OUT/'03_validare.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8.25,3.25))
    colors=[blue,orange,'#66746c']
    for (name,sc),color in zip(all_scores.items(),colors):
        fpr,tpr,_=roc_curve(y[te],sc);ax[0].plot(fpr,tpr,label=f'{name} ({roc_auc_score(y[te],sc):.2f})',color=color,lw=2)
    ax[0].plot([0,1],[0,1],'--',color='gray',lw=1);ax[0].set(xlabel='1 - specificitate',ylabel='Sensibilitate',xlim=(0,1),ylim=(0,1.02));ax[0].legend(frameon=False,fontsize=7.6,loc='lower right')
    sc=next(iter(all_scores.values())); cm=confusion_matrix(y[te],sc>0,labels=[0,1]);ax[1].imshow(cm,cmap='Blues',vmin=0,vmax=max(cm.max(),1));
    for i in range(2):
        for j in range(2): ax[1].text(j,i,str(cm[i,j]),ha='center',va='center',fontweight='bold',fontsize=18,color='white' if cm[i,j]>.6*cm.max() else '#18334a')
    ax[1].set(xticks=[0,1],yticks=[0,1],xticklabels=['Benign*','Malign'],yticklabels=['Benign*','Malign'],xlabel='Clasă prezisă',ylabel='Etichetă de referință')
    fig.tight_layout();fig.savefig(OUT/'04_test.png',bbox_inches='tight');plt.close(fig)
    # Four reproducible test lesions, one of each confusion-matrix category if available.
    preds=sc>0; samples=[]
    for yc,pc in [(0,0),(1,1),(0,1),(1,0)]:
        matching=np.flatnonzero((y[te]==yc)&(preds==pc))
        if len(matching): samples.append(int(matching[0]))
    fig,ax=plt.subplots(len(samples),3,figsize=(7,2.1*len(samples)),squeeze=False)
    demos=[]
    for row,t in enumerate(samples):
        i=te[t]; x=X[i]; yp=int(preds[t]); ds=[]
        ax[row,0].imshow(x.reshape(SIZE,SIZE),cmap='gray',vmin=0,vmax=1);ax[row,0].set_title(f'Original • {ids[i].replace("ProstateX-", "PX-")}\nRef. {label(y[i])} | Pred. {label(yp)}',fontsize=9)
        for c in (0,1):
            mu,V,_=cl[c]; V=V[:,:k]; a=(x-mu)@V/(1+ga); rec=mu+V@a
            ds.append(float(class_dist(x[None,:],cl[c],k,ga)[0]));ax[row,c+1].imshow(rec.reshape(SIZE,SIZE),cmap='gray',vmin=0,vmax=1);ax[row,c+1].set_title(f'Model {label(c)}\nD={ds[c]:.2f}',fontsize=9)
        demos.append(dict(id=str(ids[i]),reference=int(y[i]),predicted=yp,d0=ds[0],d1=ds[1],score=float(sc[t])))
    for a in ax.flat: a.axis('off')
    fig.tight_layout(pad=.6);fig.savefig(OUT/'05_exemple.png',bbox_inches='tight');plt.close(fig)
    return demos


def numerical_tests(X, cl, k, gamma):
    for mu,V,s in cl:
        B=V[:,:k]; assert np.allclose(B.T@B,np.eye(k),atol=1e-10)
        G=np.linalg.pinv(B); assert np.allclose(G,B.T,atol=1e-10)
        assert np.allclose(B@G@B,B) and np.allclose(G@B@G,G)
        assert np.allclose(B@G,(B@G).T) and np.allclose(G@B,(G@B).T)
        p=X[0]-mu; z=B.T@p
        assert np.isclose(p@p,z@z+np.linalg.norm(p-B@z)**2)
        a=z/(1+gamma); direct=np.linalg.norm(p-B@a)**2+gamma*(a@a)
        assert np.isclose(direct,class_dist(X[0:1],(mu,V,s),k,gamma)[0])
        assert np.allclose((B.T@B+gamma*np.eye(k))@a,B.T@p)


def main():
    OUT.mkdir(exist_ok=True)
    X,y,g,ids=load_data()
    tr,te=next(group_folds(X,y,g,4,SEED)); assert not set(g[tr])&set(g[te]); assert len(tr)+len(te)==len(X)
    best,bestg,sb,gb,basecv=tune(X[tr],y[tr],g[tr]);k=best['k'];ga=best['gamma'];kg=bestg['k']
    cl=fit_classes(X[tr],y[tr]);gc=fit_global(X[tr],y[tr]);b=baseline_fit(X[tr],y[tr]);numerical_tests(X[te],cl,k,ga)
    scores={'Subspații PCA':score_subspaces(X[te],cl,k,ga),'Centroid PCA':score_centroid(X[te],gc,kg),'Media ADC':baseline_score(X[te],b)}
    results={name:stats(y[te],sc) for name,sc in scores.items()}
    demos=make_figures(X,y,ids,tr,te,cl,k,ga,scores,sb,gb)
    info=dict(seed=SEED,total=len(X),patients=len(set(g)),train=len(tr),test=len(te),train_patients=len(set(g[tr])),test_patients=len(set(g[te])),train_labels=np.bincount(y[tr]).tolist(),test_labels=np.bincount(y[te]).tolist(),selected=best,selected_centroid=bestg,cv_baseline=basecv,cv_subspaces=sb,cv_centroid=gb,test_metrics=results,variance=[float(np.sum(p[2][:k]**2)/np.sum(p[2]**2)) for p in cl],examples=demos)
    # Legătura cu tema Cursului 9: corelații descriptive în PCA comună (doar antrenare).
    mu_global, V_global, _, _ = gc
    Z_global = (X[tr] - mu_global) @ V_global
    info['corelatii_absolute_moduri_1_5_antrenare'] = [float(abs(np.corrcoef(Z_global[:, j], y[tr])[0, 1])) for j in range(5)]
    (OUT/'rezumat.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(OUT/'model.npz',mu0=cl[0][0],mu1=cl[1][0],V0=cl[0][1][:,:k],V1=cl[1][1][:,:k],k=k,gamma=ga,test_indices=te)
    with (OUT/'predictii_test.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['id','pacient','referinta','predictie_subspatii','scor_subspatii','scor_centroid','scor_media_adc'])
        for j,i in enumerate(te): w.writerow([ids[i],g[i],y[i],int(scores['Subspații PCA'][j]>0),*[float(sc[j]) for sc in scores.values()]])
    print(json.dumps({a:info[a] for a in ['train','test','train_patients','test_patients','train_labels','test_labels','selected','selected_centroid','cv_baseline','test_metrics','variance','examples']},ensure_ascii=False,indent=2))
    print('Verificări matematice și separare pe pacienți: OK')

if __name__=='__main__': main()
