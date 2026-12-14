import sys,re
for l in sys.stdin:
    m=re.search(r'RESULT (\S+) c=(\d) T=(\S+) sum_tps=(\S+) .*tokens_per_step=(\S+) accept_rate=(\S+) wall_tps=(\S+)',l)
    if not m: continue
    tag,c,T,tps,tpstep,acc,w=m.groups(); c=int(c); tps=float(tps); tpstep=float(tpstep)
    agg=float(w) if w!='None' else tps
    print(f"{tag} c={c} T={T} agg_tps={agg:.0f} tok/step={tpstep:.2f} acc={acc} step_ms={1000*c*tpstep/agg:.1f}")
