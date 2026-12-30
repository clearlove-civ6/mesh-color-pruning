"""Cardinality-limited pruning of midpoint color trees. Requires NumPy."""
import numpy as np


class Forest:
    def __init__(self, active):
        self.active = active
        self.ranks = [np.full(len(a), -1, np.int32) for a in active]
        self.end = []
        def visit(d, k):
            if d == len(active) or not active[d][k]:
                return
            i = len(self.end)
            self.end.append(0)
            self.ranks[d][k] = i
            for j in range(4*k,4*k+4):
                visit(d+1,j)
            self.end[i] = len(self.end)
        for r in range(len(active[0])):
            visit(0,r)
        self.n = len(self.end)
        assert sum(int(x.sum()) for x in active)==self.n

    def gains(self, levels):
        g = np.empty(self.n)
        for d, mask in enumerate(self.active):
            diff = levels[d]-levels[d+1].reshape(-1,4).sum(axis=1)
            g[self.ranks[d][mask]] = diff[mask]
        return g

    def optimize(self, g, cap):
        """At most cap splits. Preorder skip vs buy. Skip exact ties."""
        n = self.n
        take = np.empty((n,(cap+7)//8),dtype=np.uint8)
        future = np.zeros(cap+1)
        rows = {n:future}
        for i in range(n-1,-1,-1):
            skip = rows[self.end[i]]
            buy = future[:-1]+g[i]
            take[i] = np.packbits(buy>skip[1:],bitorder='little')
            future = np.empty_like(skip)
            future[0] = 0
            np.maximum(buy,skip[1:],out=future[1:])
            rows[i] = future
            j = i+1
            while j < self.end[i]:
                del rows[j]
                j = self.end[j]
        def solution(b):
            assert 0 <= b <= cap
            chosen = np.zeros(n+1,bool)  # rank -1 is a permanent leaf
            i = 0
            while i < n and b:
                if int(take[i,(b-1)//8]) & (1<<((b-1)%8)):
                    chosen[i] = True
                    i += 1
                    b -= 1
                else:
                    i = self.end[i]
            return chosen
        return solution


def bary(x,y):
    # (1,0),(0,0),(0,1) and (1,1),(1,0),(0,1).
    t = (x+y>1).astype(np.int32)
    w = np.array([np.where(t,x+y-1,x),np.where(t,1-y,1-x-y),
                  np.where(t,1-x,y)]).T
    return t,w


def split(c,w):
    i = (w>=.5).argmax(axis=1)
    center = w.max(axis=1)<.5
    u = 2*w
    u[np.arange(len(i)),i] -= 1
    u[center] = 1-2*w[center]
    i[center] = 3
    return 4*c+i.astype(np.int32),u


def blocks(n,dx,dy):
    y,x = np.indices((n,n))
    assert n%dx == n%dy == 0
    return ((y//dy)*(n//dx)+x//dx).ravel().astype(np.int32)


def group(key):
    order = np.argsort(key,kind='stable')
    offsets = np.r_[0,np.flatnonzero(np.diff(key[order]))+1]
    count = np.diff(np.r_[offsets,len(order)])
    return order,offsets,count


class Study:
    def __init__(self,forest,codes,errors,views):
        self.forest = forest
        self.codes = codes
        self.errors = errors  # [N,3] residuals by truncation depth
        self.N = len(codes[0])
        self.views = views    # (pixel IDs, response coefficients)
        self.ranks = [rank[c] for rank,c in zip(forest.ranks,codes)]
        self.pixels = [group(p) for p,h in views]
        self.groups = {}
        assert np.all(errors[-1]==0)

    def depths(self,choice):
        d = np.zeros(self.N,dtype=np.int32)
        for ranks in self.ranks:
            d += choice[ranks]
        return d

    def residual(self,choice):
        d = self.depths(choice)
        out = np.zeros_like(self.errors[0])
        for j,e in enumerate(self.errors):
            np.copyto(out,e,where=(d==j)[:,None])
        return out

    def means(self,v,r):
        idx,start,count = self.pixels[v]
        return np.add.reduceat(r[idx],start,axis=0)/count[:,None]

    def mse(self,choice,blind=False):
        r = self.residual(choice)
        return np.array([np.mean(self.means(i,r if blind else h*r)**2)
                         for i,(p,h) in enumerate(self.views)])

    def costs(self,anchor=None,blind=False,point=False):
        """Equal area per UV sample, equal total weight per view."""
        levels = [np.zeros(2*4**d) for d in range(len(self.codes))]
        prev = None if anchor is None else self.residual(anchor)
        for v,(pix,h) in enumerate(self.views):
            if blind:
                h = 1.
            shift = 0. if prev is None else self.means(v,h*prev)[pix]-h*prev
            for d,(code,e) in enumerate(zip(self.codes,self.errors)):
                a = h*e+shift
                if point or len(self.pixels[v][1]) == self.N:
                    k = code
                    cost = np.einsum('ij,ij->i',a,a)
                else:
                    if (v,d) not in self.groups:
                        ix,st,size = group(code.astype(np.int64)*self.N+pix)
                        self.groups[v,d] = ix,st,size,code[ix[st]]
                    ix,st,size,k = self.groups[v,d]
                    s = np.add.reduceat(a[ix],st,axis=0)
                    cost = np.einsum('ij,ij->i',s,s)/size
                levels[d] += np.bincount(k,cost,minlength=len(levels[d]))
        return [a/(3*self.N*len(self.views)) for a in levels]

    def oracle(self,cap,**kwargs):
        levels = self.costs(**kwargs)
        gains = self.forest.gains(levels)
        return self.forest.optimize(gains,cap),levels[0].sum(),gains

    def improve(self,start,cap,steps=3,blind=False,point=False):
        choice = start
        score = self.mse(choice,blind).mean()
        for _ in range(steps):
            solve,const,g = self.oracle(cap,anchor=choice,blind=blind,point=point)
            assert abs(const-g[choice[:-1]].sum()-score)<1.e-10
            cand = solve(cap)
            val = self.mse(cand,blind).mean()
            bound = const-g[cand[:-1]].sum()
            assert val <= bound+1.e-10 and bound <= score+1.e-10
            if val >= score-1.e-15:
                break
            choice,score = cand,val
        return choice
