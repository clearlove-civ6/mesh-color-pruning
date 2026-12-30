"""Render numerical fields directly to lossless plots. Top row corresponds to low v."""
import struct
import zlib
import numpy as np


def chunk(tag,data):
    return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))


def png(path,rgb):
    # One pixel per sample or pixel group, expanded by nearest neighbours.
    h,w = rgb.shape[:2]
    rgb = rgb.repeat(1024//h,0).repeat(1024//w,1)
    data = b''.join(b'\0'+line.tobytes() for line in rgb.astype(np.uint8))
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1024,1024,8,2,0,0,0))+
                     chunk(b'IDAT',zlib.compress(data,6))+chunk(b'IEND',b''))


def write_panels(out,name,st,cuts):
    out = out/'panels'
    out.mkdir(exist_ok=True)
    def panel(key,a):
        png(out/(name+'-'+key+'.png'),a)
    def gray(a,size):
        return np.repeat(np.rint(a.reshape(*size,1)*255),3,axis=2)
    panel('base',np.rint(st.reference.reshape(128,128,3)*255))
    # First test view is 2 by 4 samples per pixel.
    h = st.views[0][1]
    panel('h',gray(h,(128,128)))
    for m in ('point','select'):
        panel(m,gray(st.depths(cuts[m])/6,(128,128)))
    delta = st.depths(cuts['select'])-st.depths(cuts['point'])
    palette = np.array([[180,77,32],[240,240,235],[16,116,137]])
    panel('delta',palette[1+np.sign(delta)].reshape(128,128,3))
    def energy(m):
        return np.mean(st.means(0,h*st.residual(cuts[m]))**2,axis=1)
    change = energy('point')-energy('select')
    alpha = np.minimum(abs(change)/.002,1.)[:,None]
    visual = 246*(1-alpha)+np.where((change>0)[:,None],palette[2],palette[0])*alpha
    panel('change',np.rint(visual.reshape(32,64,3)))
