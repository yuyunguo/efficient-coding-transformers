"""How close the scrambled tables of PLATEAU_PROTOCOL.md are to a sum, and further shape signals. About 30 s."""
import sys,json,itertools; sys.path.insert(0,'audit')
import numpy as np, plateau_rule_labels as D
Z=json.load(open('audit/results/plateau_rule_labels.json')); PERM=[p for p in itertools.permutations(range(5)) if p[0]==0]
def additive(g,rng,starts=60):  # best share of cells with pi(g)=(u(a)+v(b)) mod 5
    best=0
    for p in PERM:
        G=np.array(p)[g]
        for _ in range(starts//12):
            v=rng.integers(5,size=8)
            for _ in range(6):
                u=np.array([np.bincount((G[i]-v)%5,minlength=5).argmax() for i in range(8)]); v=np.array([np.bincount((G[:,j]-u)%5,minlength=5).argmax() for j in range(8)])
            best=max(best,((u[:,None]+v)%5==G).mean())
    return best
def full_half(g): # I(one full shape + half of other; q | relation known), mean
    o=[]
    for G in (g,g.T):
        c=np.einsum('jvb,abq->ajvq',D.M2,np.eye(5)[G]).astype(int); o.append((D.XT[c].sum((0,2,3))/64-2-D.XT[np.bincount(G.ravel(),minlength=5)].sum()/64+6).mean())
    return np.mean(o)
def coarse_noaxis(g):
    I=np.eye(5)[g]+np.eye(5)[(g+1)%5]; c=np.einsum('iua,jvb,abq->ijuvq',D.M2,D.M2,I,optimize=True).astype(int); x=np.where(c>0,c*np.log2(np.maximum(c,1)),0).sum((2,3,4))/128-5; t=I.sum((0,1)); return (x-(t*np.log2(t)).sum()/128+7).mean()
rng=np.random.default_rng(0)
for arm in ('structured','structured-signal','scrambled-low','scrambled-high'):
    G=[np.array(v['g']) for k,v in Z.items() if k.rsplit('_',1)[0]==arm]
    ad=[additive(g,rng) for g in G[:6]]; near=[max((g[i]==g[j]).mean() for i in range(8) for j in range(i)) for g in G]
    print(arm,'additive agreement',np.round([np.mean(ad),max(ad)],2),'full+half',round(np.mean([full_half(g) for g in G]),3),'half-split axis unknown',round(np.mean([coarse_noaxis(g) for g in G]),3),'most similar rows',round(max(near),2))
print('random table',np.round([additive(rng.permutation(D.G0.ravel()).reshape(8,8),rng) for _ in range(6)],2))
