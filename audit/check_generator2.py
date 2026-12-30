"""Validity checks for datasets_v2/generator2.py. Run from the repo root: python3 audit/check_generator2.py OUTDIR"""
import sys,time,itertools; sys.path.insert(0,'.')
import numpy as np
from scipy import ndimage
from datasets_v2.generator2 import *
M=MASKS; print('min pairwise glyph distance (of 25 cells):',min((int((M[i]!=M[j]).sum()),NAMES[i]+NAMES[j]) for i,j in itertools.combinations(range(8),2)))
DS=199   # outside every planned block
t=time.time(); D={s:Generator2(n,s,DS) for s,n in (('train',40000),('val',5000),('test',10000))}; print('gen s',round(time.time()-t))
def decode(img,perm):
    lab,n=ndimage.label(img>95,np.ones((3,3))); assert n==2,n
    o=[]
    for sl in ndimage.find_objects(lab):
        h=sl[0].stop-sl[0].start; w=sl[1].stop-sl[1].start; assert h==w and h%5==0; c=h//5
        g=(img[sl]>95)[c//2::c,c//2::c]; k=int(np.where((M==g).all((1,2)))[0][0]); o.append((h,list(perm).index(k),sl[0].start+h/2,sl[1].start+w/2))
    o.sort(reverse=True); A,B=o; assert A[0]>B[0]
    return A[1],B[1],SECTORS.index((int(np.sign(B[2]-A[2])),int(np.sign(B[3]-A[3]))))
for s,d in D.items():
    ok=np.mean([decode(im,d.perm)==tuple(f) for im,f in zip(d.images_u8,d.factor_array)]); print(s,'decoder accuracy',ok*100)
L={s:set(d.latents) for s,d in D.items()}; print('shared latents',len(L['train']&L['test']),len(L['train']&L['val']),len(L['val']&L['test']),'unique train',len(L['train']))
from sklearn.tree import DecisionTreeClassifier as T
def tr(f,y,name):
    X,Z=f(D['train']),f(D['test']); m=T(max_depth=12,min_samples_leaf=20).fit(X,y(D['train'])); print(name,round(100*m.score(Z,y(D['test'])),1))
lat=lambda c:(lambda d:np.array(d.latents)[:,c]); fac=lambda i:(lambda d:d.factor_array[:,i]); hsh=lambda d:d.labels.numpy()
tr(lat([5,6]),fac(2),'A position -> relation (chance 25)'); tr(lat([3,4]),hsh,'sizes -> hash10 (chance ~10)')
px=lambda d:np.c_[(d.images_u8>95).sum((1,2)),d.images_u8.max((1,2))]
tr(px,hsh,'ink area+intensity -> hash10'); tr(px,fac(2),'ink area+intensity -> relation')
for m in ('hash10','lut10g1'):
    y=D['train'].relabel(m).labels.numpy(); print(m,'class share %',np.round(100*np.bincount(y)/len(y),1).tolist())
D['train'].relabel('hash10')
# best guess given partial info
c=np.array([(a,b,r) for a in range(8) for b in range(8) for r in range(4)]); h=(c[:,0]*32+c[:,1]*4+c[:,2])%10
def orc(keys,y): 
    g={}; [g.setdefault(tuple(k),[]).append(v) for k,v in zip(c[:,keys],y)]; return 100*sum(max(np.bincount(v)) for v in g.values())/256
lt=np.array([Generator2.label_modes['lut10g1'][0](q) for q in c]); print('oracle relation only: hash10 %.1f lut %.1f; shapes only: %.1f %.1f'%(orc([2],h),orc([2],lt),orc([0,1],h),orc([0,1],lt)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,4,figsize=(12,6.4))
for r in range(4):
    for row in range(2):
        i=np.where(D['train'].factor_array[:,2]==r)[0][row]; f=D['train'].factor_array[i]; p=D['train'].perm
        ax[row,r].imshow(D['train'].images_u8[i],cmap='gray',vmin=0,vmax=255); ax[row,r].axis('off'); ax[row,r].set_title(f"A={NAMES[p[f[0]]]} B={NAMES[p[f[1]]]} B is {['upper right','upper left','lower left','lower right'][r]}",fontsize=9)
plt.tight_layout(); plt.savefig(sys.argv[1]+'/g2_preview.png',dpi=80)
