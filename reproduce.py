"""Run public tests, or add --body /path/to/Body.vpc for the restricted case."""
import argparse
import csv
from pathlib import Path
import numpy as np
from charts import NAMES, synthetic
from small import all_cuts,compare_exact

OUT = Path(__file__).resolve().parent/'results'


def verify():
    # All 17 x 17 cuts in a pair of depth-two trees. Check every anchor/target
    # pair as well as the exact budget optimum of its surrogate.
    st = synthetic(1,n=16,depth=2)
    f = st.forest
    cuts = all_cuts()
    truth = np.array([st.mse(c).mean() for c in cuts])
    counts = cuts.sum(axis=1)
    for j,anchor in enumerate(cuts):
        sol,c,g = st.oracle(10,anchor=anchor)
        upper = c-cuts[:,:-1]@g
        point = st.costs(anchor=anchor,point=True)
        loose = point[0].sum()-cuts[:,:-1]@f.gains(point)
        assert np.all(truth<=upper+1.e-11) and np.all(upper<=loose+1.e-11)
        assert abs(upper[j]-truth[j])<1.e-11
        for b in range(11):
            opt = sol(b)
            assert opt.sum()<=b
            assert abs(c-g@opt[:-1]-upper[counts<=b].min())<1.e-11
    print('Checked 83521 bound pairs and 3179 budget optima.',flush=True)


def compare(name,train,test,caps,depths,extra=None,dense=None):
    f = train.forest
    assert np.array_equal(f.end,test.forest.end)
    opts = [('blind',dict(blind=True)),('point',dict(point=True)),('group',{})]
    solves = {m:train.oracle(max(caps),**kw)[0] for m,kw in opts}
    data = []
    for b,d in zip(caps,depths):
        fixed = np.zeros(f.n+1,bool)
        for r in f.ranks[:d]:
            fixed[r[r>=0]]=True
        assert fixed.sum()==b
        cuts = {'uniform':fixed}
        for m,kw in opts:
            cuts[m] = solves[m](b)
            cuts[m+'3'] = train.improve(cuts[m],b,**kw)
        # Two initializations, same true training criterion. Never inspect the
        # second lattice when deciding which cut to keep.
        cuts['restart'] = train.improve(cuts['point'],b)
        cuts['select'] = min((cuts['restart'],cuts['group3']),
                             key=lambda q:train.mse(q).mean())
        cuts['pdual'] = min((cuts['point3'],train.improve(cuts['group'],b,point=True)),
                            key=lambda q:train.mse(q).mean())
        if dense and b==682:
            from panels import write_panels
            write_panels(OUT,name,test,cuts)
            if name=='Tiles':
                from export_model import export
                full = np.ones(f.n+1,bool)
                full[-1] = False
                export(OUT/'models',f,{'full':full,'point':cuts['point'],'grouped':cuts['select']})
        for m,q in cuts.items():
            assert q.sum()<=b
            v = test.mse(q)
            row = dict(chart=name,cap=b,method=m,used=int(q.sum()),
                       fit=float(train.mse(q).mean()),test=float(v.mean()),
                       mean_splits=float(test.depths(q).mean()))
            row.update({'test'+str(j+1):float(z) for j,z in enumerate(v)})
            if dense:
                row['dense'] = float(dense.mse(q).mean())
            if extra:
                row.update(extra(f,q,b,m))
            data.append(row)
        print(name,b,'test MSE x 1e6',*(round(r['test']*1e6,3) for r in data[-len(cuts):]),flush=True)
    return data


def write(file,rows):
    with (OUT/file).open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(data):
    methods = list(dict.fromkeys(r['method'] for r in data))
    for b in sorted(set(r['cap'] for r in data)):
        rows = [r for r in data if r['cap']==b]
        def values(key,m):
            return np.array([r[key] for r in rows if r['method']==m])
        test = values('test','select')
        for m in methods:
            s = values('test',m)
            yield dict(cap=b,method=m,mean_fit=values('fit',m).mean(),
                       mean_test=s.mean(),mean_splits=values('mean_splits',m).mean(),
                       change_percent=100*(1-test.mean()/s.mean()),
                       paired_wins=int((test<s-1.e-15).sum()),count=len(s))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--body',type=Path)
    p.add_argument('--only-body',action='store_true')
    opt = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if not opt.only_body:
        verify()
        write('small.csv',list(compare_exact()))
        data = []
        for i,name in enumerate(NAMES):
            data += compare(name,synthetic(i),synthetic(i,test=True),[42,170,682],[3,4,5],
                            dense=synthetic(i,test=True,n=256,dense=True))
        write('charts.csv',data)
        write('summary.csv',list(summarize(data)))
        control = compare('NoOverlay',synthetic(0,control=True),
                          synthetic(0,test=True,control=True),[170],[4])
        assert abs(control[2]['test']-control[6]['test'])<1e-13
        write('control.csv',control)
    if opt.body:
        from badge import run
        run(opt.body,compare,write)
    elif opt.only_body:
        p.error('--only-body requires --body')


if __name__=='__main__':
    main()
