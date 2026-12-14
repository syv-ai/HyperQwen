# usage: interf.py TAG [TEMP]  : stream B decodes (short prose prompt, 2500 tok); after 6 s stream A submits a fresh 32K prompt
# (nonce defeats prefix cache). Reports B tok/s before A, during A's prefill (A start -> A first token), after; A TTFT.
# The 32K prompt is prompt32k_A.txt in $HQ_PROMPTS (default: $HQ_OUT, else the current directory; see mkprompts.py).
import sys,threading,time,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
os.environ['P5_NONCE']='1'
import p5bench as p
tag=sys.argv[1]; T=float(sys.argv[2]) if len(sys.argv)>2 else 0.0
H=os.path.dirname(os.path.abspath(__file__)); p.SUFFIX=open(H+'/suffix.txt').read()
pb=open(H+'/prose.txt').read(); pa=open(os.path.join(os.environ.get('HQ_PROMPTS') or os.environ.get('HQ_OUT') or '.','prompt32k_A.txt')).read()
out={}
tb=threading.Thread(target=p.run,args=(pb,3000,T,'xhigh',out,'B')); p.SUFFIX_B=''
tb.start(); time.sleep(6)
ta0=time.time(); ta=threading.Thread(target=p.run,args=(pa,300,T,'xhigh',out,'A')); ta.start(); ta.join(); tb.join()
A=out['A'];B=out['B'];ts=B['ts']
def rate(a,b):
    n=sum(1 for t in ts if a<=t<b); return n/(b-a) if b>a else 0
# B tokens come in chunks per step; ts are per SSE chunk so count chunk text tokens approx via ntok/len(ts)
k=B['ntok']/len(ts)
pre=rate(ts[0]+1,ta0)*k; dur=rate(ta0,A['first'])*k; post=rate(A['first']+1,min(A['t1'],B['t1']))*k
stall=max((b-a) for a,b in zip(ts,ts[1:]) if a>ta0-1)
print(f"INTERF {tag} T={T} B_before={pre:.0f} B_during_A_prefill={dur:.0f} B_after(2 streams)={post:.0f} A_ttft={A['ttft']:.1f}s A_ptok={A['ptok']} B_max_stall={stall:.2f}s B_ntok={B['ntok']}",flush=True)
