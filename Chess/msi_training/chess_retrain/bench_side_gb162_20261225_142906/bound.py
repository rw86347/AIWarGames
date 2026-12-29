import json, glob, math
rows=[]
for f in sorted(glob.glob("results_sf*_nolook*.jsonl")): 
    for l in open(f): rows.append(json.loads(l))
def expect(e,o): return 1/(1+10**((o-e)/400))
def ll(e, rs):
    t=0
    for r in rs:
        p=expect(e,r["elo"]); s=r["score"]
        t += s*math.log(p)+(1-s)*math.log(1-p)
    return t
for label, rs in [("all", rows), ("low only", [r for r in rows if r["elo"]<=1700]), ("1320 only", [r for r in rows if r["elo"]==1320])]:
    grid=[x/10 for x in range(-5000,32000)]
    best=max(grid, key=lambda e: ll(e, rs)); m=ll(best, rs)
    # one-sided 95% upper: 2*dll = chi2 90% = 2.706 -> dll 1.353
    up=[e for e in grid if e>=best and ll(e, rs) >= m-1.353]
    # two-sided 95 profile
    ins=[e for e in grid if ll(e, rs) >= m-1.92]
    pts=sum(r["score"] for r in rs)
    print(label, "games", len(rs), "points", pts, "MLE %.0f"%best, "one-sided95 upper %.0f"%max(up), "two-sided [%.0f, %.0f]"%(min(ins), max(ins)))
# rule of three style: 0 wins; draws
