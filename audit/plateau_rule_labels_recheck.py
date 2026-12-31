"""Recheck of the label tables in plain Python, sharing no code with plateau_rule_labels.py."""
import json,math
from collections import Counter,defaultdict
Z=json.load(open('audit/results/plateau_rule_labels.json')); S=[(a,b,r) for a in range(8) for b in range(8) for r in range(4)]
ent=lambda xs:-sum(c/len(xs)*math.log2(c/len(xs)) for c in Counter(xs).values())
I=lambda f,y:ent([f(s) for s in S])+ent(y)-ent([(f(s),v) for s,v in zip(S,y)])
def A(f,y):
    d=defaultdict(Counter); [d[f(s)].update([v]) for s,v in zip(S,y)]; return sum(max(c.values()) for c in d.values())/2.56
arms=defaultdict(list); seen=defaultdict(set)
for k,z in Z.items():
    g=z['g']; arm=k.rsplit('_',1)[0]
    q=[g[r//2][a][b] if arm=='shift-free' else (g[a][b]+r//2)%5 for a,b,r in S]; y=[2*v+(0 if 'nobit' in arm else s[2]%2) for v,s in zip(q,S)]
    assert abs(I(lambda s:s[2]%2,q))<1e-12; assert str(g) not in seen[arm]; seen[arm].add(str(g))
    if arm=='structured-signal': assert len(set(map(tuple,g)))==5==len(set(zip(*g)))
    arms[arm].append([I(lambda s:s[2],y)]+[sum(I(lambda s:(s[i],c(s[2])),y)-I(lambda s:c(s[2]),y) for i in(0,1))/2 for c in(lambda r:r%2,lambda r:r)]+[max(Counter(y).values())/2.56]+[A(f,y) for f in(lambda s:s[2],lambda s:s[:2],lambda s:(s[0],s[1],s[2]%2),lambda s:(s[0],s[1],s[2]//2),lambda s:(s[0],s[1],s[2] in(0,3)),lambda s:(s[0],s[2]),lambda s:(s[1],s[2]))])
print('rel sh|bit sh|rel const accR accAB +bit +axis +third accAR accBR')
for k,v in arms.items(): print(k,len(v),*[f'{sum(c)/len(c):.3f}({max(c):.3f})' for c in zip(*v)])
