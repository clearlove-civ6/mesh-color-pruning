"""Closed-form inputs. Each source mesh has two triangles and six split levels."""
import numpy as np
from prune import Forest, Study, bary, split, blocks

TRAIN = [(2,2),(4,4),(8,8)]
TEST = [(2,4),(4,2),(4,8),(8,4)]
NAMES = ['Weave','Ripple','Bands','Tiles','Grooves','Rings','Scales','Relief']


def signal(i,x,y):
    s = lambda t: np.sin(2*np.pi*t)
    a,b = x-.48,y-.51
    r = np.hypot(a,b)
    phase = [12*x+1.3*s(3*y),22*r+1.2*s(2*x),9*x+17*y,
             13*x,17*x+1.2*s(4*y),26*r,11*y+.45*s(12*x),18*x*y+2*s(3*x)]
    z = s(phase[i])
    t = s(9*y-5*x+.35*s(2*x))
    if i==3:
        # A residual sin(k*pi) can flip a discontinuity. Test the exact
        # dyadic argument for a multiple of pi before taking the sign.
        z = np.where(((26*x)%1==0)|((22*y)%1==0),0.,np.sign(z*s(11*y)))
    if i==2:
        z = np.tanh(6*z)
    detail = (.43+.57*s(x/2)**2) if i%2==0 else (.35+.65*s(y/2)**2)
    c = np.stack([.45+.23*z*detail+.13*x,.48+.21*t-.17*z*detail,
                  .31+.15*z*detail+.26*y+.08*s(25*x-11*y)],axis=-1)
    return np.rint(np.clip(c,0,1)*255)/255


def transmission(i,x,y,width):
    # Fixed vector masks made from a rectangle, ellipse, bars and an annulus.
    a,b = x-.5,y-.5
    angle = (i%4)*np.pi/8
    u = np.cos(angle)*a+np.sin(angle)*b
    v = np.cos(angle)*b-np.sin(angle)*a
    shape = [np.maximum(abs(u)-.34,abs(v)-.29),
             np.hypot(u,.86*v)-.37,
             np.maximum(abs((u+.1)%.20-.1)-.055,abs(v)-.41),
             abs(np.hypot(u,1.24*v)-.31)-.148][i%4]
    mask = np.clip(.5-shape*160,0,1)
    opacity = np.interp(width,[1,2,4,8],[1.,.96,.74,.18])
    return (1-opacity*mask)[:,None]


def child_vertices(v):
    a,b,c = v.transpose(1,0,2)
    x,y,z = (a+b)/2,(b+c)/2,(c+a)/2
    return np.array([[a,x,z],[x,b,y],[z,y,c],[y,z,x]]).transpose(2,0,1,3).reshape(-1,3,2)


def grid(n,test):
    y,x = np.indices((n,n))
    sx,sy = (.817,.193) if test else (.5,.5)
    return (x.ravel()+sx)/n,(y.ravel()+sy)/n


def synthetic(i,test=False,n=128,depth=6,control=False,dense=False):
    if dense:
        assert test and n==256
    x,y = grid(n,test)
    code,w = bary(x,y)
    v = np.array([[[1,0],[0,0],[0,1]],[[1,1],[1,0],[0,1]]],float)
    codes,colors = [],[]
    for d in range(depth+1):
        rgb = signal(i,v[:,:,0],v[:,:,1])
        colors.append(np.einsum('ij,ijk->ik',w,rgb[code]))
        codes.append(code)
        if d<depth:
            v = child_vertices(v)
            code,w = split(code,w)
    errors = [q-colors[-1] for q in colors]
    forest = Forest([np.ones(2*4**j,bool) for j in range(depth)])
    sizes = [(2*a,2*b) for a,b in TEST] if dense else (TEST if test else TRAIN)
    views = [(blocks(n,a,b),np.ones((len(x),1)) if control else
              transmission(i,x,y,np.sqrt(a*b)*128/n)) for a,b in sizes]
    study = Study(forest,codes,errors,views)
    study.reference = colors[-1]
    return study
