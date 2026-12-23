"""Floating-point attack on the proof of Theorem 15 of the paper, beta_4 = 1/4 (not part of the proof).
1. For labels (+-a1, +-a2) and the weights of the certificate leaf chosen by (a1, a2, eta = 1-|W_34|^2), minimise over
   Hermitian unitaries W and over b the smallest eigenvalue of [[D(b), -(s/2)W],[-(s/2)W, D(-b)]]
   (the matrix K_b of Lemma 17; eta is the epsilon of Lemma 19).
2. From the definition of I3322: random strategies on C^4 x C^dB: 1/4 - I >= <psi| block form |psi> >= 0
   (the inequality in the proof of Lemma 17)."""
import json, sys
import numpy as np
from multiprocessing import Pool
S3=np.sqrt(3); Hp=lambda x:5/8+S3/4-x*x/2-x/2
LO,HI,X0,P1=.84,.92,.51,.785       # ends of the root boxes: a2 in the strip [LO, HI] with a1 <= X0, or outside with a1 <= P1
C=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'upper_bound_d4.json'))
def leaf(tree,box,pt):
    box=[list(b) for b in box]
    while tree[0]<0:
        ax=-1-tree[0];m=sum(box[ax])/2
        if pt[ax]<=m: tree=tree[1];box[ax][1]=m
        else: tree=tree[2];box[ax][0]=m
    return tree
def weights(a1,a2,W):
    """labels order +a1,-a1,+a2,-a2; a1 <= X0 if a2 is in the strip (the rest is treated by both parties)"""
    s1,s2=np.sqrt(1-a1*a1),np.sqrt(1-a2*a2)
    if LO<=a2<=HI:
        assert a1<=X0
        e=max(0.,min(1.,1-abs(W[2,3])**2)); t,c=leaf(C['star2'],[(0,X0),(LO,HI),(0,1)],(a1,a2,e)); t/=1024;c/=4096
        al3=Hp(a2)-c*e; return np.array([s1*t/2,s1/2/t,al3,s2*s2/4/al3])
    t1,t2=leaf(C['plain2a'],[(0,P1),(0,LO)],(a1,a2)) if a2<LO else leaf(C['plain2b'],[(0,P1),(HI,1)],(a1,a2))
    t1/=1024;t2/=1024; return np.array([s1*t1/2,s1/2/t1,s2*t2/2,s2/2/t2])
BG=np.unique(np.r_[np.linspace(0,1,41),S3/2+np.linspace(-.05,.05,11)])
def lam(a1,a2,W,bs=BG):
    al=weights(a1,a2,W); u=np.array([a1,-a1,a2,-a2]); n=len(bs)
    T=np.zeros((n,8,8),complex); i=np.arange(4)
    T[:,i,i]=1.25-al-u/2-bs[:,None]*(u-.5); T[:,i+4,i+4]=1.25-al-u/2+bs[:,None]*(u-.5)
    s=np.sqrt(1-bs**2)[:,None,None]/2; T[:,:4,4:]=-s*W; T[:,4:,:4]=-s*W
    e=np.linalg.eigvalsh(T)[:,0]; k=e.argmin(); return e[k],bs[k]
def her(rng,n=4): X=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); return X+X.conj().T
def sgn(X): w,V=np.linalg.eigh(X); return (V*np.where(w>=0,1.,-1.))@V.conj().T
def attack(seed):
    rng=np.random.default_rng(seed); worst=(9,)
    for _ in range(12):
        a2=rng.choice([rng.uniform(LO,HI),S3/2,rng.uniform(.8,1),rng.uniform(0,1)],p=[.45,.25,.2,.1])
        a1=min(a2,rng.choice([rng.uniform(0,X0),rng.uniform(.4,X0)])) if LO<=a2<=HI else rng.uniform(0,min(a2,P1))
        if rng.random()<.5:
            X=np.zeros((4,4),complex);X[2,3]=X[3,2]=1;X[0,1]=X[1,0]=rng.choice([1,-1,0]);X[0,0]=rng.normal()*.1;X[1,1]=rng.normal()*.1;X=X+rng.choice([.03,.1,.3,1])*her(rng)
        else: X=her(rng)
        f=lam(a1,a2,sgn(X))[0]; h=.3; strip=LO<=a2<=HI      # the moves keep a2 in the strip or a1, a2 fixed
        for _ in range(500):
            Y=X/np.linalg.norm(X)*2+h*her(rng)/4; b1,b2=a1,a2
            move=rng.random()>=.5
            if strip:
                if move: b2=np.clip(a2+h*.05*rng.normal(),LO,HI)
                b1=np.clip(a1+h*.3*rng.normal(),0,X0)
            g=lam(b1,b2,sgn(Y))[0]
            if g<f: X,f,a1,a2=Y,g,b1,b2;h=min(.5,h*1.3)
            else: h=max(1e-5,h*.96)
        W=sgn(X); fine=lam(a1,a2,W,np.linspace(0,1,4001))
        if fine[0]<worst[0]: worst=(fine[0],a1,a2,1-abs(W[2,3])**2,fine[1])
    return worst
def endtoend(seed):
    rng=np.random.default_rng(seed); mn=low=9
    for _ in range(400):
        dB=int(rng.integers(2,7)); a2=rng.uniform(0,1) if rng.random()<.4 else rng.uniform(LO,HI); a1=rng.uniform(0,X0)
        if a1>a2:a1,a2=a2,a1
        ZA=np.diag([a1,-a1,a2,-a2]).astype(complex); XA=np.zeros((4,4),complex); XA[0,1]=XA[1,0]=np.sqrt(1-a1*a1); XA[2,3]=XA[3,2]=np.sqrt(1-a2*a2)
        W=sgn(her(rng)); rng.normal(size=(2,4,4))    # unused draw, kept so that the random numbers are those of the run quoted in the paper
        A=[(np.eye(4)+ZA-XA)/2,(np.eye(4)+ZA+XA)/2,(np.eye(4)+W)/2]
        one=np.eye(4); oB=np.eye(dB); K=np.kron; B=[(sgn(her(rng,dB))+oB)/2 for _ in range(3)]
        I3=(-K(A[1],oB)-K(one,B[0])-2*K(one,B[1])+K(A[0],B[0])+K(A[0],B[1])+K(A[1],B[0])+K(A[1],B[1])-K(A[0],B[2])+K(A[1],B[2])-K(A[2],B[0])+K(A[2],B[1]))
        V=np.linalg.eigh(I3)[1]; z=rng.normal(size=4*dB)+0j
        al=weights(a1,a2,W); u=np.diag(ZA).real; ZB=B[0]+B[1]-oB; XB=B[1]-B[0]
        form=K(np.diag(1.25-al-u/2),oB)-K(ZA-one/2,ZB)-K(W,XB)/2
        for v in (V[:,-1],V[:,-2],z/np.linalg.norm(z)):
            I=(v.conj()@I3@v).real; q=(v.conj()@form@v).real; mn=min(mn,.25-I-q)
        low=min(low,np.linalg.eigvalsh(form)[0])
    return mn,low
if __name__=='__main__':
    with Pool(12) as p:
        r=sorted(p.map(attack,range(96),chunksize=1)); print('attack: smallest eigenvalue found %.3e at a1=%.4f a2=%.4f eta=%.4f b=%.4f'%r[0])
        print('  next:',[('%.1e'%x[0],round(x[1],3),round(x[2],4),round(x[3],3),round(x[4],3)) for x in r[1:7]])
        e=p.map(endtoend,range(48)); print('end to end: min of (1/4 - I - form) = %.3e (>=0 expected); min eigenvalue of the form = %.3e (>=0 expected)'%(min(x[0] for x in e),min(x[1] for x in e)))
