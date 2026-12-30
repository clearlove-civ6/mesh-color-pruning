"""Export the procedural Tiles fields in Fig. 1 as stand-alone ASCII PLY models."""
from pathlib import Path
import numpy as np
from charts import child_vertices,signal,NAMES

def export(directory,forest,cuts):
    directory.mkdir(exist_ok=True)
    i = NAMES.index('Tiles')
    for name,cut in cuts.items():
        vertices = np.array([[[1,0],[0,0],[0,1]],[[1,1],[1,0],[0,1]]],float)
        alive = np.ones(2,bool)
        faces = []
        for d in range(7):
            split = cut[forest.ranks[d]] if d<6 else np.zeros(len(vertices),bool)
            assert not np.any(split & ~alive)
            faces.append(vertices[alive & ~split])
            if d<6:
                alive = np.repeat(split,4)
                vertices = child_vertices(vertices)
        faces = np.concatenate(faces)
        n = len(faces)
        assert n==2+3*cut.sum()
        # Orient the surface normal toward +Z. No welding across levels.
        xy = faces[:,[0,2,1]].reshape(-1,2)
        rgb = np.rint(255*signal(i,xy[:,0],xy[:,1])).astype(int)
        path = Path(directory)/('Tiles-'+name+'.ply')
        with path.open('w',encoding='ascii',newline='\n') as f:
            f.write('ply\nformat ascii 1.0\ncomment Linear RGB base before overlay\n')
            f.write(f'element vertex {3*n}\nproperty float x\nproperty float y\nproperty float z\n')
            f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
            f.write(f'element face {n}\nproperty list uchar int vertex_indices\nend_header\n')
            for (x,y),(r,g,b) in zip(xy,rgb):
                f.write(f'{x:g} {y:g} 0 {r} {g} {b}\n')
            for j in range(0,3*n,3):
                f.write(f'3 {j} {j+1} {j+2}\n')
