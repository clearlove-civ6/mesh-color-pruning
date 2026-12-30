"""Compare CSVs with the archived results. Run reproduce.py first."""
import argparse
import csv
from pathlib import Path
from math import isclose

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--badge',action='store_true',help='check badge.csv after supplying --body to reproduce.py')
opt = p.parse_args()
for name in (['badge'] if opt.badge else ['charts','summary','control','small']):
    def rows(folder):
        with (root/folder/(name+'.csv')).open(encoding='utf-8') as f:
            return list(csv.DictReader(f))
    ref,obs = rows('reference'),rows('results')
    assert len(ref)==len(obs)
    for i,(a,b) in enumerate(zip(ref,obs)):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if k in ('chart','method','cap','used','body_bytes','paired_wins','count'):
                ok = v==b[k]
            else:
                ok = isclose(float(v),float(b[k]),rel_tol=1.e-8,abs_tol=1.e-10)
            if not ok:
                raise ValueError(f'{name}.csv row {i+2} {k} expected {v}, found {b[k]}')
    print(f'{name}.csv matched {len(ref)} rows')
if not opt.badge:
    for kind,n in [('full',8192),('point',2048),('grouped',2048)]:
        path=root/'results'/'models'/('Tiles-'+kind+'.ply')
        lines=path.read_text(encoding='ascii').splitlines()
        assert f'element face {n}' in lines and f'element vertex {3*n}' in lines
        body=lines[lines.index('end_header')+1:]
        assert len(body)==4*n
        vv=[list(map(float,row.split())) for row in body[:3*n]]
        area2=0.
        for j,record in enumerate(body[3*n:]):
            assert list(map(int,record.split()))==[3,3*j,3*j+1,3*j+2]
            a,b,c=vv[3*j:3*j+3]
            d=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
            assert d>0
            area2+=d
        assert abs(area2-2)<1.e-9
        print(path.name,n,'triangles, area 1')
