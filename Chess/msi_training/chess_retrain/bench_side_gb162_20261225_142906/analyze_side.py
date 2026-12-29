import json, glob, math, collections, sys
pat = sys.argv[1]
rows=[]
for f in sorted(glob.glob(pat)):
    for l in open(f): rows.append(json.loads(l))
by=collections.defaultdict(list)
for r in rows: by[r["elo"]].append(r)
def elo_perf(opp,s):
    s=min(max(s,1e-3),1-1e-3); return opp+400*math.log10(s/(1-s))
tot=[]
for elo in sorted(by):
    rs=by[elo]; w=sum(r["score"]==1 for r in rs); d=sum(r["score"]==.5 for r in rs); l=sum(r["score"]==0 for r in rs)
    s=(w+.5*d)/len(rs)
    cw=sum(r["score"] for r in rs if r["nnue_white"]); nw=sum(r["nnue_white"] for r in rs)
    cb=sum(r["score"] for r in rs if not r["nnue_white"]); nb=len(rs)-nw
    print(f"SF{elo}: +{w} ={d} -{l} n={len(rs)} score={s*100:.1f}% perf={elo_perf(elo,s):.0f} | asWhite {cw}/{nw} asBlack {cb}/{nb}")
    print("   reasons:", dict(collections.Counter(("W" if r["score"]==1 else "D" if r["score"]==.5 else "L")+":"+r["reason"] for r in rs)))
    print("   openings:", sorted(set((r["idx"], r["nnue_white"]) for r in rs)))
    tot+=rs
def expect(e,o): return 1/(1+10**((o-e)/400))
def ll_of(e):
    ll=0
    for r in tot:
        p=expect(e,r["elo"]); s=r["score"]
        ll+= s*math.log(p)+(1-s)*math.log(1-p)
    return ll
best=max(((x/10, ll_of(x/10)) for x in range(5000,32000)), key=lambda t:t[1])
inside=[x/10 for x in range(5000,32000) if ll_of(x/10)>=best[1]-1.92]
print(f"MLE Elo {best[0]:.0f}  95% profile interval [{min(inside):.0f}, {max(inside):.0f}]  games={len(tot)}")
st=[s for r in tot for s in r["stats"]]
if st and len(st[0])==4:
    deps=collections.Counter(s[0] for s in st)
    print("moves",len(st),"avg depth %.2f avg nodes %.0f nps %.0f avg time %.3f"%(sum(s[0] for s in st)/len(st), sum(s[1] for s in st)/len(st), sum(s[1] for s in st)/sum(s[2] for s in st), sum(s[2] for s in st)/len(st)))
    print("depth dist", sorted(deps.items()))
    print("moves at depth>=2: %d of %d" % (sum(1 for s in st if s[0]>=2), len(st)))
else:
    print("net moves", len(st), "avg candidate moves evaluated %.1f" % (sum(s[0] for s in st)/max(1,len(st))), "avg net move time %.4fs" % (sum(s[1] for s in st)/max(1,len(st))))
    print("eval calls", sum(r.get("evals",0) for r in tot), "go(search) calls", sum(r.get("go_calls",0) for r in tot), "modes", set(r.get("mode") for r in tot))
