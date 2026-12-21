import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(8)
csv, out = sys.argv[1], sys.argv[2]; seeds = [int(s) for s in sys.argv[3].split(',')]
df = pd.read_csv(csv)
sig = ['ax','ay','az','gx','gy','gz']; mot = ['motor0','motor1','motor2','motor3']
fly = np.where(df[mot].mean(axis=1).values > 0.05)[0]; df = df.iloc[fly[0]:fly[-1]+1].reset_index(drop=True)
Xr = df[sig].values.astype(np.float32); U = df[mot].values.astype(np.float32)
n = len(Xr); i1, i2 = int(.7*n), int(.8*n)
mu, sd = Xr[:i1].mean(0), Xr[:i1].std(0)+1e-6
Xr = (Xr-mu)/sd
K = 9; ker = np.ones(K)/K   # zero-phase moving average (~45 ms) -> low-passed target
Xs = np.stack([np.convolve(np.pad(Xr[:,c],(K//2,K//2),mode='edge'), ker, mode='valid') for c in range(6)],1).astype(np.float32)
W, FW, HS = 64, 40, [10,20,40]
def windows(lo, hi, stride):
    idx = np.arange(lo+W, hi-FW, stride)
    past = np.stack([Xr[i-W:i] for i in idx]); fut = np.stack([Xr[i:i+FW] for i in idx])
    ys = np.stack([Xs[i+h-1] for i in idx for h in HS]).reshape(len(idx),-1)
    yr = np.stack([Xr[i+h-1] for i in idx for h in HS]).reshape(len(idx),-1)
    return [torch.tensor(v) for v in (past, fut, ys, U[idx-1], yr)]
tr = windows(0,i1,4); te = windows(i2,n,2)
def metrics(pred, y):
    e = (pred-y).reshape(len(y), len(HS), 6); v = y.reshape(len(y),len(HS),6)
    return {f"{HS[k]*5}ms": (e[:,k].pow(2).mean().sqrt().item(), 1-(e[:,k].pow(2).sum()/((v[:,k]-v[:,k].mean(0))**2).sum()).item()) for k in range(len(HS))}
def auroc(s_neg, s_pos):
    s = torch.cat([s_neg, s_pos]); r = s.argsort().argsort().float()+1
    return ((r[len(s_neg):].sum() - len(s_pos)*(len(s_pos)+1)/2)/(len(s_neg)*len(s_pos))).item()
def train(fwd, params, epochs, lr=2e-3, bs=256, ema=None):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4); N = len(tr[0])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs*(N//bs))
    for ep in range(epochs):
        perm = torch.randperm(N)
        for s in range(N//bs):
            ix = perm[s*bs:(s+1)*bs]; loss = fwd([t[ix] for t in tr]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ema: ema()
class GRU(nn.Module):
    def __init__(s, h=64): super().__init__(); s.g = nn.GRU(10,h,batch_first=True); s.o = nn.Linear(h,18)
    def forward(s,p,u): o,_ = s.g(torch.cat([p,u[:,None].expand(-1,p.shape[1],-1)],2)); return s.o(o[:,-1])
D = 64
def enc(): return nn.Sequential(nn.Conv1d(6,32,5,padding=2), nn.GELU(), nn.Conv1d(32,64,5,stride=2,padding=2), nn.GELU(),
    nn.Conv1d(64,64,5,stride=2,padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64,D))
class JEPA(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = enc(); s.tgt = enc(); s.tgt.load_state_dict(s.enc.state_dict())
        s.pred = nn.Sequential(nn.Linear(D+4,128), nn.GELU(), nn.Linear(128,D))
        for p in s.tgt.parameters(): p.requires_grad = False
    def z(s,p): return s.enc(p.transpose(1,2))
    def ema(s, m=0.99):
        with torch.no_grad():
            for a,b in zip(s.tgt.parameters(), s.enc.parameters()): a.mul_(m).add_(b.detach(), alpha=1-m)
    def latent_err(s, p, u, f):
        with torch.no_grad(): return (s.pred(torch.cat([s.z(p),u],1)) - s.tgt(f.transpose(1,2))).abs().mean(1)
    def loss(s,b):
        z = s.z(b[0]); pz = s.pred(torch.cat([z,b[3]],1))
        with torch.no_grad(): t = s.tgt(b[1].transpose(1,2))
        return F.smooth_l1_loss(pz,t) + F.relu(1-torch.sqrt(z.var(0)+1e-4)).mean()
def faults(fut, yr, g):
    """returns {name: (corrupted future window, corrupted raw horizon targets)}"""
    N = len(fut); t = torch.arange(FW).float(); out = {}
    ph = torch.rand(N,1,generator=g)*6.28; vib = torch.zeros(N,FW,6); vib[:,:,:3] = torch.sin(2*3.1416*40*t/200+ph)[:,:,None]*1.0
    bias = torch.zeros(N,FW,6); bias[:,:,3:] = 1.5
    stuck = torch.zeros(N,FW,6); stuck[:,:,2] = fut[:,:1,2]-fut[:,:,2]   # az flatlines
    for name, d in (('vibration40Hz',vib),('gyro_bias',bias),('az_stuck',stuck)):
        yc = yr.clone().reshape(N,len(HS),6)
        for k,h in enumerate(HS): yc[:,k] += d[:,h-1]
        out[name] = (fut+d, yc.reshape(N,-1))
    return out
rows = []
for seed in seeds:
    torch.manual_seed(seed); np.random.seed(seed); print("seed", seed, flush=True)
    models = {}
    # ridge
    f = lambda d: torch.cat([d[0].flatten(1), d[3]],1); A = torch.cat([f(tr), torch.ones(len(tr[0]),1)],1)
    w = torch.linalg.solve(A.T@A + torch.eye(A.shape[1]), A.T@tr[2])
    models['ridge_AR'] = lambda p,u: torch.cat([torch.cat([p.flatten(1),u],1), torch.ones(len(p),1)],1)@w
    gru = GRU(); train(lambda b: F.mse_loss(gru(b[0],b[3]), b[2]), gru.parameters(), 8); gru.eval()
    models['GRU64'] = lambda p,u: gru(p,u)
    j = JEPA(); train(j.loss, [p for p in j.parameters() if p.requires_grad], 12, ema=j.ema); j.eval()
    with torch.no_grad(): Ztr = torch.cat([j.z(tr[0]), tr[3]],1)
    head = nn.Linear(D+4,18); o = torch.optim.Adam(head.parameters(),1e-2)
    for _ in range(400): l = F.mse_loss(head(Ztr), tr[2]); o.zero_grad(); l.backward(); o.step()
    models['JEPA_probe'] = lambda p,u: head(torch.cat([j.z(p),u],1))
    models['last_value'] = lambda p,u: p[:,-1].repeat(1,3)
    with torch.no_grad():
        for name, m in models.items():
            for hz,(rmse,r2) in metrics(m(te[0],te[3]), te[2]).items():
                rows.append(dict(seed=seed, task='forecast_smoothed', model=name, item=hz, RMSE=rmse, R2=r2))
        # anomaly detection AUROC
        g = torch.Generator().manual_seed(seed+100); flt = faults(te[1], te[4], g)
        base = {name: (m(te[0],te[3]) - te[4]).abs().mean(1) for name,m in models.items()}
        base_j = j.latent_err(te[0], te[3], te[1])
        for fname,(fc, yc) in flt.items():
            for name,m in models.items():
                rows.append(dict(seed=seed, task='anomaly_AUROC', model=name, item=fname, AUROC=auroc(base[name], (m(te[0],te[3])-yc).abs().mean(1))))
            rows.append(dict(seed=seed, task='anomaly_AUROC', model='JEPA_latent', item=fname, AUROC=auroc(base_j, j.latent_err(te[0],te[3],fc))))
        print("embedding std", j.z(te[0]).std(0).mean().item(), flush=True)
r = pd.DataFrame(rows); r.to_csv(out, index=False)
f = r[r.task=='forecast_smoothed'].groupby(['model','item'])[['RMSE','R2']].agg(['mean','std']).round(3); print(f)
a = r[r.task=='anomaly_AUROC'].groupby(['model','item'])['AUROC'].agg(['mean','std']).round(3); print(a)
