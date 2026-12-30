"""Non-distributing parser for one locally supplied VPC. No model is written."""
import hashlib
import lzma
import struct
import json
import numpy as np
from charts import grid
from prune import Forest,Study,bary,split,blocks

DIGEST = 'e1df62580c9ca4202c65ec5bcecee67030688d7f3a4a0ef4250a36e76a4b3a4a'


def framed(b):
    j = 4+struct.unpack_from('<I',b)[0]
    return j,json.loads(b[4:j])


class Badge:
    def __init__(self,path):
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest()!=DIGEST:
            raise ValueError('This test needs the pinned version of Body.vpc.')
        codec = dict(format=lzma.FORMAT_RAW,filters=[dict(id=lzma.FILTER_LZMA1,
            dict_size=1<<24,lc=source[8],lp=0,pb=source[9],nice_len=128,mode=lzma.MODE_NORMAL)])
        raw = lzma.decompress(source[12:],**codec)
        assert lzma.compress(raw,**codec)==source[12:]
        h,m = framed(raw)
        net = raw[h:h+m['net']]
        _,rig = framed(net)
        ops = rig['commands'][120:]
        assert all(op[0]=='exact' and (op[3]==5121 or op[1]==0) for op in ops)
        j = len(net)-sum(op[1]*op[2] for op in ops)
        colors = np.frombuffer(net,np.uint8,4*ops[0][1],offset=j).reshape(4,-1).T
        self.corners = colors[np.array([[6982,6981,6980],[6983,6982,6980]]),:3]/255.
        j = h+m['net']
        for key,n,t in m['fields']:
            if key==124:
                break
            j += n+13*t
        assert (key,n,t)==(124,33851,304630)
        roots = raw[j:j+n]
        offset = j+n
        masks = raw[offset:offset+t]
        planes = np.frombuffer(raw,np.uint8,12*t,offset=offset+t).reshape(4,t,3)
        rgb = np.stack((planes[0]+planes[1],planes[0],planes[0]+planes[2]),axis=-1)
        # Skip the trees before the two badge faces using the DFS child count.
        at = 0
        todo = sum(roots[:7358])
        while todo:
            todo += masks[at].bit_count()-1
            at += 1
        first = at
        self.mid = [np.zeros((2*4**d,3,3)) for d in range(9)]
        active = [np.zeros(len(v),bool) for v in self.mid]
        def read(d,k):
            nonlocal at
            active[d][k] = True
            self.mid[d][k] = rgb[at]/255.
            mask = masks[at]
            at += 1
            for i in range(4):
                if mask & (1<<i):
                    read(d+1,4*k+i)
        read(0,0)
        read(0,1)
        self.forest = Forest(active)
        assert at-first==self.forest.n==25700
        self.raw,self.h,self.off,self.t = raw,h,offset,t
        self.first,self.last,self.planes,self.codec = first,at,planes,codec
        self.masks = np.frombuffer(masks,np.uint8)
        self.cache = {}

    def size(self,f,cut,b,m):
        cachekey = np.packbits(cut).tobytes()
        if cachekey in self.cache:
            return self.cache[cachekey]
        first,last = self.first,self.last
        keep = np.ones(self.t,bool)
        keep[first:last] = cut[:-1]
        masks = self.masks.copy()
        # Both root flags must reflect the new cut. Rebuild only the child masks.
        head = bytearray(self.raw[:self.off])
        for k,rank in enumerate(f.ranks[0]):
            head[self.off-33851+7358+k] = int(cut[rank])
        for d,r in enumerate(f.ranks[:-1]):
            idx = np.flatnonzero(r>=0)
            ch = f.ranks[d+1].reshape(-1,4)[idx]
            masks[first+r[idx]] = (cut[ch]*[1,2,4,8]).sum(axis=1)
        head = head.replace(b'[124,33851,304630]',('[124,33851,%d]'%keep.sum()).encode())
        tail = self.raw[self.off+13*self.t:]
        new = bytes(head)+masks[keep].tobytes()+self.planes[:,keep,:].tobytes()+tail
        assert len(self.raw)-len(new)==13*(f.n-int(cut.sum()))
        packed = lzma.compress(new,**self.codec)
        assert lzma.decompress(packed,**self.codec)==new
        result = dict(body_bytes=len(packed)+12)
        self.cache[cachekey] = result
        return result


def smooth(a,b,x):
    t = np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


def response(u,v,s):
    """RGB derivative of the fixed paper/ink compositor with respect to base RGB."""
    x = 906-(771.9492797851562+u*(905.4200439453125-771.9492797851562))
    y = 548-(343.9114990234375+v*(548.3208618164062-343.9114990234375))
    dx,dy = abs(x-66.85)-62.3,abs(y-98.35)-97.3
    dist = np.hypot(dx.clip(0),dy.clip(0))+np.minimum(np.maximum(dx,dy),0)
    k = (1-smooth(-2,.65,dist))*(1-smooth(.85,2.25,s))
    k[(x<.5)|(x>134.2)|(y<-.5)|(y>204.3)] = 0.
    text = (x>=22)&(x<=110)&(((y>=26)&(y<37))|((y>140)&(y<=179)))
    micro = (y>=33.75)&(y<37)
    text &= ~(micro&((x<50)|(x>83.6)))
    fade = np.where(micro,smooth(.18,.63,s),
                    np.where(y>=152,smooth(.32,.77,s),smooth(.5,1.15,s)))
    a = text*k*fade*(1+.127*(1-smooth(25,167,y)))
    return (1-k[:,None])+a[:,None]*[1.158,1.17,1.17]


def badge_study(data,test=False,n=256):
    x,y = grid(n,test)
    c,w = bary(x,y)
    tri = data.corners[c]
    codes,values = [],[]
    active = data.forest.active
    alive = np.ones(n*n,bool)
    for d in range(10):
        codes.append(c)
        a = np.einsum('ij,ijk->ik',w,tri)
        if d:
            a[~alive] = values[-1][~alive]
        values.append(a)
        if d==9:
            break
        alive &= active[d][c]
        mids = data.mid[d][c]
        c,w = split(c,w)
        kind = c%4
        children = np.array([[0,3,5],[3,1,4],[5,4,2],[4,5,3]])
        tri = np.concatenate((tri,mids),axis=1)[np.arange(n*n)[:,None],children[kind]]
    lin = [np.where(a>=.04045,((a+.055)/1.055)**2.4,a/12.92) for a in values]
    views = [(1,1,.25),(2,2,.75),(4,4,1.5),(8,8,2.25)]
    if test:
        views = [(1,2,.5),(2,1,1.),(2,4,1.25),(4,2,1.75),(4,8,2.)]
    return Study(data.forest,codes,[a-lin[-1] for a in lin],
                 [(blocks(n,dx,dy),response(x,y,s)) for dx,dy,s in views])


def run(path,compare,write):
    data = Badge(path)
    full = np.ones(data.forest.n+1,bool)
    full[-1] = False
    assert data.size(data.forest,full,0,'')['body_bytes']==3315072
    rows = compare('Badge',badge_study(data),badge_study(data,True),
                   [170,682,2730],[4,5,6],data.size)
    assert [r['body_bytes'] for r in rows if r['method']=='uniform']==[3183762,3186989,3198495]
    write('badge.csv',rows)
