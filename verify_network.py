"""Floating-point checks of the explicit looped Transformer constructions.

Part 1 builds the width-32 block of Proposition 3 from the exact table of
Eq. (18) and compares its three-loop free rollout with the rational
trajectory and with the risk 1/3 + Phi(L) for L in {4, 8, 16, 32}.

Part 2 builds the width-16(r+1) copying blocks of Theorem 3 for r = 1, ..., 5
and checks that the holding block reproduces the reference states while the
sign-flipping block reverses them at loop r + 1.

All computations use float64 on one CPU thread; no parameter is trained.
"""
import math
from fractions import Fraction as Q
from itertools import product
import torch
from torch import nn

def signs(n):
    return product((-1,1),repeat=n)

def construction(L):
    def eta(x,a):
        return Q(1, 5 + 2*(1 if x == a == 1 else 3)*L**2)
    def first(x,a):
        return a*(1-eta(x,a))
    def second(x,a,b):
        if b == a:
            return 2*a
        j = 0 if x == a else (3 if x == -1 else 1)
        return a*Q(2*j*L, 5+2*j*L**2)
    tab={}
    for x,a,b,c in signs(4):
        third = 4*a*eta(x,a) if b == -a and c == a else a+b
        for z,p,y in [(0,0,first(x,a)),(first(x,a),first(a,b),second(x,a,b)),
                      (second(x,a,b),second(a,b,c),third)]:
            assert tab.setdefault((x,a,z,p),y)==y
    return tab

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(123)
print("torch",torch.__version__)

@torch.no_grad()
def test(L):
    tab = construction(L)
    dim = 32
    basis = (torch.eye(dim)[::2]-torch.eye(dim)[1::2])/math.sqrt(2)
    A, B, E = basis[:3],basis[3:6],basis[6]
    pre=nn.LayerNorm(dim)
    mid=nn.LayerNorm(dim)
    post=nn.LayerNorm(dim)
    attn=nn.MultiheadAttention(dim,4,bias=False,batch_first=True).eval()
    attn.in_proj_weight.zero_()
    attn.out_proj.weight.zero_()
    for j,w in enumerate((-0.5,1.5)):
        q=j*8
        attn.in_proj_weight[2*dim+q:2*dim+q+3].copy_(A)
        attn.out_proj.weight[:,q:q+3].copy_(w*B.T)
    ff=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim,bias=False))
    for t in ff.parameters():
        t.zero_()
    def embed(x,z):
        return torch.stack((x,z,1-z.abs()),-1)@A
    x,a,z,p=torch.tensor([[float(w) for w in k] for k in tab]).T
    H=embed(x,z)+(pre(embed(a,p))@A.T)@B
    Y=torch.tensor([float(w) for w in tab.values()])
    N=len(Y)
    W=Y*torch.sqrt((H.square().sum(dim=1)+dim*post.eps)/(dim-Y.square()))
    # Among 4096 random unit directions, keep the one whose sorted projections
    # have the largest minimum adjacent gap.
    gen=torch.Generator().manual_seed(123)
    V=torch.randn((4096,6),generator=gen)
    V=V/V.norm(dim=1,keepdim=True)@basis[:6]
    R=(mid(H)@V.T).sort(dim=0).values
    margin, idx=R.diff(dim=0).amin(dim=0).max(dim=0)
    v=V[idx]
    xi=R[:,idx]
    threshold=torch.cat((xi[:1]-margin,xi[:-1]+xi.diff()/4))
    c=32/margin
    ff[0].weight[:N].copy_(c*v)
    ff[0].bias[:N].copy_(-c*threshold)
    M=ff[:2](mid(H))[:,:N]/c
    coeff=torch.linalg.solve(M,W)
    ff[2].weight[:,:N].copy_(E[:,None]*(coeff/c))
    table_err=((post(H+ff(mid(H)))@E)-Y).abs().max().item()
    n=4
    X=torch.Tensor(list(signs(n)))
    Yexact=X.roll(1,dims=1)+X.roll(2,dims=1)
    mask=torch.full((4,n,n),float('-inf'))
    i=torch.arange(n)
    mask[:,i,i]=0
    mask[:,i,(i-1)%n]=torch.Tensor([-math.log(3),math.log(3),0.,0.])[:,None]
    mask=mask.repeat(len(X),1,1)
    z=torch.zeros_like(X)
    exact=[[0]*n for _ in signs(n)]
    se=[]
    errs=[]
    for k in range(1,4):
        raw=embed(X,z)
        g=pre(raw)
        h=raw+attn(g,g,g,attn_mask=mask,need_weights=False)[0]
        z=post(h+ff(mid(h)))@E
        exact=[[tab[X0[t],X0[t-1],w[t],w[t-1]] for t in range(n)]
               for X0,w in zip(signs(n),exact)]
        target=torch.tensor([[float(b) for b in w] for w in exact])
        errs.append(float((z-target).abs().max()))
        se.append((z-Yexact).square().mean())
    phi=Q(1,20+24*L**2)+Q(1,60+24*L**2)
    err=float(torch.stack(se).mean())-float(phi+Q(1,3))
    assert max(errs) < 1e-8 and abs(err) < 1e-8
    print('L',L,'rows',N,'proj',int(idx),'gap',float(margin),'scale',float(c),'cond',float(torch.linalg.cond(M)),'table max err',table_err,'step max err',errs,'risk error',err)

for L in [4,8,16,32]:
    test(L)


SIGNS = (-1, 1)

def ring_transformer():
    torch.manual_seed(123)

    @torch.no_grad()
    def verify(r, bad):
        # Orthonormal channels with zero mean across coordinates.
        d, m = 16*(r+1), 2*r+1
        basis = (torch.eye(d)[::2]-torch.eye(d)[1::2])/math.sqrt(2)
        a, b, out = basis[:m], basis[m:2*m], basis[2*m:2*m+2*r]
        pre = nn.LayerNorm(d)
        attn = nn.MultiheadAttention(d, 4, bias=False, batch_first=True).eval()
        ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,2*d), nn.GELU(),
                           nn.Linear(2*d,d,bias=False))
        post = nn.LayerNorm(d)
        attn.in_proj_weight.zero_()
        attn.out_proj.weight.zero_()
        for j, factor in enumerate((-0.5,1.5)):
            ix = j*(d//4)
            attn.in_proj_weight[2*d+ix:2*d+ix+m].copy_(a*math.sqrt((r+1)/d+pre.eps))
            attn.out_proj.weight[:,ix:ix+m].copy_(factor*b.T)
        ff[1].weight.zero_()
        ff[1].bias.zero_()
        ff[3].weight.zero_()
        h2 = 2*math.erf(math.sqrt(2))
        channel = 0
        def add(vector, shift, dest, coeff):
            nonlocal channel
            ff[1].weight[channel].copy_(vector * math.sqrt(2*(r+1)/d+ff[0].eps))
            ff[1].bias[channel] = shift
            ff[3].weight[:,channel].copy_(coeff*dest)
            channel += 1
        def copy_linear(src, dest):
            add(src, 0, dest, 1)
            add(-src, 0, dest, -1)
        # The predecessor vector b encodes (x, z_1, ..., z_r, 1-|z_1|, ..., 1-|z_r|).
        for j in range(r):
            copy_linear(b[j],out[j])
            if j:
                copy_linear(b[r+j],out[r+j])
            if bad:
                for s in SIGNS:
                    for t in SIGNS:
                        add(t*(b[j] - s*b[-1]), t*s, out[j], -2*s/h2)
        assert channel <= 2*d
        worst = 0.0
        for n in (r+2, r+3):
            inputs = torch.Tensor(list(product(SIGNS,repeat=n)))
            z = torch.zeros(len(inputs),n,r)
            mask = torch.full((4,n,n),float("-inf"))
            ij = torch.arange(n)
            mask[:,ij,ij] = 0
            mask[:,ij,(ij-1)%n] = torch.Tensor([-math.log(3),math.log(3),0,0])[:,None]
            mask = mask.repeat(len(inputs),1,1)
            for step in range(1,r+2):
                h = torch.cat((inputs[...,None],z,1-z.abs()),dim=-1) @ a
                q = pre(h)
                h = h + attn(q,q,q,attn_mask=mask,need_weights=False)[0]
                h = h + ff(h)
                z = post(h) @ out[:r].T * math.sqrt((3*r+2)/d + post.eps)
                exact = torch.stack([inputs.roll(j,dims=1) if j<=step else torch.zeros_like(inputs)
                                     for j in range(1,r+1)],dim=-1)
                if bad and step==r+1:
                    exact = -exact
                worst = max(worst, float((z-exact).abs().max()))
        assert worst < 1e-9, (r,bad,worst)
        print("Transformer r",r,"flips" if bad else "holds","maximum error",f"{worst:.3g}")
    for r in (1,2,3,4,5):
        verify(r,False)
        verify(r,True)

ring_transformer()
