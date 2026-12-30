"""Recompute per-pixel pruning costs for the five garment views. No model is saved."""
import argparse
import csv
from pathlib import Path
import numpy as np
from badge import Badge, badge_study
from panels import png

ROOT = Path(__file__).resolve().parent
SIZE = [(1,2),(2,1),(2,4),(4,2),(4,8)]


def run(path):
    data = Badge(path)
    train = badge_study(data)
    test = badge_study(data,True)
    cap = 2730
    starts = [train.oracle(cap,point=p)[0](cap) for p in (True,False)]
    cuts = {k:min((train.improve(q,cap,point=p) for q in starts),
                  key=lambda choice:train.mse(choice).mean())
            for k,p in [('pdual',True),('select',False)]}
    with (ROOT/'reference/badge.csv').open(encoding='utf-8') as f:
        ref = {r['method']:r for r in csv.DictReader(f) if int(r['cap'])==cap}
    for k,q in cuts.items():
        assert q.sum()==cap and abs(train.mse(q).mean()-float(ref[k]['fit']))<1.e-10
    dest = ROOT/'results'/'badge-panels'
    dest.mkdir(parents=True,exist_ok=True)
    r = {k:test.residual(q) for k,q in cuts.items()}
    summary = []
    for v,((dx,dy),(ix,h)) in enumerate(zip(SIZE,test.views)):
        energy = {}
        for k in cuts:
            rgb = test.means(v,h*r[k])
            energy[k] = (rgb**2).mean(axis=1)
            expected = float(ref[k][f'test{v+1}'])
            assert abs(energy[k].mean()-expected)<1.e-10
        delta = energy['pdual']-energy['select']
        avg = {k:float(e.mean()) for k,e in energy.items()}
        summary.append(dict(view=v+1,width=dx,height=dy,**avg,difference=delta.mean(),
                            reduction_percent=100*delta.mean()/avg['pdual']))
        # Pixel area is proportional to the box in chart space. Low v is on top.
        t = np.minimum(np.abs(delta)/.002,1.)[:,None]
        rgb = np.where((delta>0)[:,None],[16,116,137],[180,77,32])
        plot = np.rint(246*(1-t)+t*rgb).reshape(256//dy,256//dx,3)
        png(dest/f'view-{v+1}.png',plot)
    with (dest/'views.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=summary[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
    print('Checked both cuts and all ten view means against reference/badge.csv.')
    print('Five signed maps and views.csv are in results/badge-panels.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--body',type=Path,required=True)
    run(p.parse_args().body)
