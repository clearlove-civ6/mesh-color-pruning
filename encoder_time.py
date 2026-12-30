"""Optional offline timing. A run writes results/local_time.csv, never the reference."""
from time import perf_counter_ns
from statistics import median
from charts import synthetic,NAMES
from reproduce import OUT,write

def fit(st,method,b=682):
    # Include grouping, solver, updates and selection. No reuse across timed calls.
    st.groups.clear()
    t = perf_counter_ns()
    p = st.oracle(b,point=True)[0](b)
    if method == 'point':
        q = p
    else:
        g = st.oracle(b)[0](b)
        a = [st.improve(x,b,point=(method=='pdual')) for x in [p,g]]
        q = min(a,key=lambda z:st.mse(z).mean())
    ms = (perf_counter_ns()-t)/1.e6
    return ms,st.mse(q).mean()

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    st = synthetic(NAMES.index('Tiles'))
    methods = ['point','pdual','select']
    for m in methods:
        fit(st,m)
    rows = []
    for i in range(5):
        for m in methods[i%3:]+methods[:i%3]:
            ms,score = fit(st,m)
            rows.append(dict(trial=i+1,method=m,ms=ms,fit=score))
    write('local_time.csv',rows)
    for m in methods:
        print(m,'median milliseconds',median(r['ms'] for r in rows if r['method']==m))
