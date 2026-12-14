import json,sys,os
def load(t): return {x['id']:x for x in json.load(open(os.path.join(os.environ.get('HQ_OUT','.'),f'lp-{t}.json')))}
def cmp(a,b):
    A,B=load(a),load(b);div=0;rows=[];tot=0;same_tok=0
    for k in A:
        x,y=A[k],B[k];n=min(len(x['toks']),len(y['toks']));tot+=n
        d=next((i for i in range(n) if x['toks'][i]!=y['toks'][i]),None)
        if d is None and len(x['toks'])!=len(y['toks']): d=n
        if d is None: same_tok+=n;rows.append((k,n,None,None));continue
        div+=1;same_tok+=d
        gap=None
        if d<n:
            # top-2 gap on side b at divergence (logprob margin between its top1 and top2)
            t=y['top'][d];gap=abs(t[0][1]-t[1][1]) if len(t)>1 else None
            gap2=None
            t2=x['top'][d];gap2=abs(t2[0][1]-t2[1][1]) if len(t2)>1 else None
            gap=(round(gap,3),round(gap2,3))
        rows.append((k,n,d,gap))
    print(f'{a} vs {b}: prompts diverging {div}/{len(A)}; identical-prefix tokens {same_tok}/{tot}')
    for r in rows: print('  ',r)
cmp('nospec','nospec2');cmp('spec','nospec');cmp('spec2','nospec2');cmp('spec','spec2')
