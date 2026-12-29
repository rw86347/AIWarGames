import json, math, collections
def load(fs):
    rows=[]
    for f in fs:
        rows += [json.loads(l) for l in open(f)]
    return rows
def expect(e,o): return 1/(1+10**((o-e)/400))
def perf(o,s):
    s=min(max(s,1e-3),1-1e-3); return o+400*math.log10(s/(1-s))
def report(name, rows):
    by=collections.defaultdict(list)
    for r in rows: by[r["elo"]].append(r)
    print("==", name, "games", len(rows), "keys", sorted(rows[0].keys()))
    for elo in sorted(by):
        rs=by[elo]; w=sum(r["score"]==1 for r in rs); d=sum(r["score"]==.5 for r in rs); l=sum(r["score"]==0 for r in rs)
        s=(w+.5*d)/len(rs)
        cw=sum(r["score"] for r in rs if r["net_white"]); nw=sum(r["net_white"] for r in rs)
        cb=sum(r["score"] for r in rs if not r["net_white"])
        extra=""
        if "avg_sims" in rs[0]:
            extra=" avg_sims=%.1f avg_t=%.3f" % (sum(r["avg_sims"] for r in rs)/len(rs), sum(r["avg_time"] for r in rs)/len(rs))
        print("SF%d: +%d =%d -%d n=%d score=%.1f%% perf=%.1f | asWhite %.1f/%d asBlack %.1f/%d%s" % (elo,w,d,l,len(rs),s*100,perf(elo,s),cw,nw,cb,len(rs)-nw,extra), dict(collections.Counter(r["reason"] for r in rs)))
        print("   openings:", sorted(set(r["opening"] for r in rs)))
    def ll(e):
        t=0
        for r in rows:
            p=min(max(expect(e,r["elo"]),1e-12),1-1e-12); s=r["score"]
            t += s*math.log(p)+(1-s)*math.log(1-p)
        return t
    best=max(((x/10, ll(x/10)) for x in range(15000,34000)), key=lambda t:t[1])
    inside=[x/10 for x in range(15000,34000) if ll(x/10)>=best[1]-1.9207]
    print("MLE %.1f profile95 [%.1f, %.1f]" % (best[0], min(inside), max(inside)))
    info=0
    for r in rows:
        p=expect(best[0], r["elo"]); info += p*(1-p)*(math.log(10)/400)**2
    se=1/math.sqrt(info)
    print("Fisher SE %.1f normal95 [%.1f, %.1f]" % (se, best[0]-1.96*se, best[0]+1.96*se))
report("1ply", load(["results_1ply_sf2100.jsonl","results_1ply_sf2250.jsonl"]))
report("look", load(["results_look_sf2400.jsonl","results_look_sf2700.jsonl"]))
