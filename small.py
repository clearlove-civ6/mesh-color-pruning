"""Compare the bounded updates with exhaustive minimization of the true fit."""
import itertools
import numpy as np
from charts import synthetic,NAMES


def all_cuts():
    choices = [(False,)*5]+[(True,)+v for v in itertools.product([False,True],repeat=4)]
    return np.array([a+b+(False,) for a in choices for b in choices])


def compare_exact():
    choices = all_cuts()
    counts = choices.sum(axis=1)
    for i,name in enumerate(NAMES):
        st = synthetic(i,n=16,depth=2)
        truth = np.array([st.mse(c).mean() for c in choices])
        init = [st.oracle(9,point=p)[0] for p in (True,False)]
        for b in range(1,10):
            starts = [opt(b) for opt in init]
            def score(q):
                return float(st.mse(q).mean())
            def best(point):
                return min(score(st.improve(q,b,point=point)) for q in starts)
            opt = float(truth[counts<=b].min())
            row = dict(chart=name,cap=b,optimum=opt,point=score(starts[0]),
                       group=score(starts[1]),pdual=best(True),select=best(False))
            assert min(row['pdual'],row['select'])>=opt-1e-12
            yield row
