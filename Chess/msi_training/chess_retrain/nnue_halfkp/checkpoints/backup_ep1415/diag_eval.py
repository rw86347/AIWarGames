
import sys, glob, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser("~/chess_retrain/nnue_halfkp"))
from train_nnue import HalfKPNNUE, unpack_board_packed, decode_legacy_idx, EVAL_SCALE
dev = torch.device("cuda")
fs = sorted(glob.glob(os.path.expanduser("~/chess_retrain/shards/shard_*.npz")))
S=[];NS=[];CP=[];W=[];SID=[]
for fp in fs:
    d=np.load(fp); sid=int(os.path.basename(fp)[6:12])
    cp=-d["cp"].astype(np.float32); wdl=1.0-d["wdl"].astype(np.float32)
    if "board_packed" in d: w,b,stm=unpack_board_packed(d["board_packed"])
    else: w,b,stm=decode_legacy_idx(d["idx"])
    S.append(np.where(stm[:,None]==0,w,b)); NS.append(np.where(stm[:,None]==0,b,w)); CP.append(cp); W.append(wdl); SID.append(np.full(len(cp),sid))
S=torch.from_numpy(np.concatenate(S).astype(np.int64)); NS=torch.from_numpy(np.concatenate(NS).astype(np.int64))
CP=torch.from_numpy(np.concatenate(CP)); W=torch.from_numpy(np.concatenate(W)); SID=np.concatenate(SID)
T=0.75*torch.sigmoid(CP/EVAL_SCALE)+0.25*W
N=len(S); n_val=min(50000,max(1000,N//20))
print("N",N,"files",len(fs))
def ev(model, idx):
    model.eval(); se=0; ae=0; n=0
    with torch.no_grad():
        for s in range(0,len(idx),8192):
            b=idx[s:s+8192]
            lg=model(S[b].to(dev),NS[b].to(dev))
            se+=float(((torch.sigmoid(lg)-T[b].to(dev))**2).sum()); ae+=float((lg*EVAL_SCALE-CP[b].to(dev)).abs().sum()); n+=len(b)
    return se/n, ae/n
models={}
for name in ["backup_ep1415/chess_nnue.bin","backup_ep1415/latest_nnue.pt","backup_ep1415/best_nnue.pt"]:
    p=os.path.expanduser("~/chess_retrain/nnue_halfkp/checkpoints/"+name)
    m=HalfKPNNUE()
    if p.endswith(".pt"): m.load_state_dict(torch.load(p,map_location="cpu",weights_only=False)["model"])
    else:
        import struct
        buf=open(p,"rb").read(); off=8+20
        def rd(shape):
            global off
            k=int(np.prod(shape)); a=np.frombuffer(buf,dtype="<f4",count=k,offset=off).reshape(shape).copy(); off+=4*k; return torch.from_numpy(a)
        sd=m.state_dict()
        ftw=rd((40960,256)); sd["ft.weight"][:40960]=ftw; sd["ft.weight"][40960]=0
        sd["ft_b"]=rd((256,)); sd["l1.weight"]=rd((32,512)); sd["l1.bias"]=rd((32,)); sd["l2.weight"]=rd((32,32)); sd["l2.bias"]=rd((32,)); sd["out.weight"]=rd((1,32)); sd["out.bias"]=rd((1,))
        m.load_state_dict(sd); print("bin parsed bytes", off, len(buf))
    models[name]=m.to(dev)
sets = {
 "old tail-50k of current data": np.arange(N-n_val,N),
 "shard109 (unseen by ep1415)": np.where(SID==109)[0],
 "shards100-104": np.where((SID>=100)&(SID<=104))[0],
 "all d16 shards 70-108": np.where((SID>=70)&(SID<=108))[0],
 "d16 train part (70-108 minus last 50k)": np.where((SID>=70)&(SID<=108)&(np.arange(N)<N-n_val))[0],
}
for sn, idx in sets.items():
    print(sn, "n=",len(idx), "sid range", SID[idx].min(), SID[idx].max())
    for mn,m in models.items():
        mse,mae=ev(m, torch.from_numpy(idx.astype(np.int64)))
        print(f"   {mn}: mse={mse:.5f} mae={mae:.1f}cp")

