import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(8)
csv, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(csv)
sig = ['ax','ay','az','gx','gy','gz']; mot = ['motor0','motor1','motor2','motor3']
m = df[mot].mean(axis=1).values
fly = np.where(m > 0.05)[0]; a, b = fly[0], fly[-1]
df = df.iloc[a:b+1].reset_index(drop=True)
print(f"flight segment: {len(df)} rows, {(df.timestamp_ms.iloc[-1]-df.timestamp_ms.iloc[0])/1000:.0f}s")
X = df[sig].values.astype(np.float32); U = df[mot].values.astype(np.float32)
n = len(X); i1, i2 = int(.7*n), int(.8*n)
mu, sd = X[:i1].mean(0), X[:i1].std(0)+1e-6
X = (X-mu)/sd
W, FW, HS = 64, 40, [10,20,40]       # past window, future window, horizons (50/100/200ms)
def windows(lo, hi, stride):
    idx = np.arange(lo+W, hi-FW, stride)
    past = np.stack([X[i-W:i] for i in idx]); fut = np.stack([X[i:i+FW] for i in idx])
    y = np.stack([X[i+h-1] for i in idx for h in HS]).reshape(len(idx), -1)
    u = U[idx-1]
    return [torch.tensor(v) for v in (past, fut, y, u)]
tr = windows(0, i1, 4); va = windows(i1, i2, 4); te = windows(i2, n, 2)
print("windows", len(tr[0]), len(va[0]), len(te[0]))
def metrics(pred, y):
    e = (pred-y).reshape(len(y), len(HS), 6)
    return {f"{HS[k]*5}ms": (e[:,k].abs().mean().item(), e[:,k].pow(2).mean().sqrt().item()) for k in range(len(HS))}
res = {}
# baseline 1: last value
last = te[0][:,-1].repeat(1, len(HS)); res['last_value'] = (metrics(last, te[2]), 0, 0.0)
# baseline 2: ridge AR on flattened window (+motors)
def feat(d): return torch.cat([d[0].flatten(1), d[3]], 1)
A = feat(tr); lam = 1.0
Aa = torch.cat([A, torch.ones(len(A),1)], 1)
w = torch.linalg.solve(Aa.T@Aa + lam*torch.eye(Aa.shape[1]), Aa.T@tr[2])
def ridge(d): f = feat(d); return torch.cat([f, torch.ones(len(f),1)],1)@w
res['ridge_AR'] = (metrics(ridge(te), te[2]), w.numel(), 0.0)
def train(model, fwd, params, epochs, lr=2e-3, bs=256, ema=None):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    N = len(tr[0]); steps = epochs*(N//bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for ep in range(epochs):
        perm = torch.randperm(N); tot = 0
        for s in range(N//bs):
            ix = perm[s*bs:(s+1)*bs]
            loss = fwd([t[ix] for t in tr]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ema: ema()
            tot += loss.item()
        print(f"  ep{ep} loss {tot/(N//bs):.4f}", flush=True)
def timeit(f, x):
    with torch.no_grad():
        for _ in range(20): f(x)
        t = time.perf_counter()
        for _ in range(200): f(x)
    return (time.perf_counter()-t)/200*1000
# baseline 3: GRU
class GRU(nn.Module):
    def __init__(s, h=64):
        super().__init__(); s.g = nn.GRU(6+4, h, batch_first=True); s.o = nn.Linear(h, 6*len(HS))
    def forward(s, p, u): 
        o,_ = s.g(torch.cat([p, u[:,None].expand(-1,p.shape[1],-1)],2)); return s.o(o[:,-1])
gru = GRU(); print("GRU"); train(gru, lambda b: F.mse_loss(gru(b[0],b[3]), b[2]), gru.parameters(), 8)
gru.eval()
with torch.no_grad(): res['GRU64'] = (metrics(gru(te[0],te[3]), te[2]), sum(p.numel() for p in gru.parameters()), timeit(lambda x: gru(x, te[3][:1]), te[0][:1]))
# JEPA: conv encoder, EMA target encoder on future window, latent predictor conditioned on motors, var-reg
D = 64
def enc(): return nn.Sequential(nn.Conv1d(6,32,5,padding=2), nn.GELU(), nn.Conv1d(32,64,5,stride=2,padding=2), nn.GELU(),
                                nn.Conv1d(64,64,5,stride=2,padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64,D))
class JEPA(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = enc(); s.tgt = enc(); s.tgt.load_state_dict(s.enc.state_dict())
        s.pred = nn.Sequential(nn.Linear(D+4,128), nn.GELU(), nn.Linear(128,D))
        for p in s.tgt.parameters(): p.requires_grad = False
    def z(s, p): return s.enc(p.transpose(1,2))
    def ema(s, m=0.99):
        with torch.no_grad():
            for a,b in zip(s.tgt.parameters(), s.enc.parameters()): a.mul_(m).add_(b.detach(), alpha=1-m)
    def loss(s, b):
        z = s.z(b[0]); pz = s.pred(torch.cat([z, b[3]],1))
        with torch.no_grad(): t = s.tgt(b[1].transpose(1,2))
        std = torch.sqrt(z.var(0)+1e-4)
        return F.smooth_l1_loss(pz, t) + 1.0*F.relu(1-std).mean()
j = JEPA(); print("JEPA pretrain")
train(j, lambda b: j.loss(b), [p for p in j.parameters() if p.requires_grad], 12, ema=j.ema)
j.eval()
# probe: frozen encoder -> linear head (also uses motors)
with torch.no_grad(): Z = lambda d: torch.cat([j.z(d[0]), d[3]], 1)
with torch.no_grad(): Ztr = Z(tr); Zte = Z(te)
head = nn.Linear(D+4, 6*len(HS)); opt = torch.optim.Adam(head.parameters(), 1e-2)
for _ in range(400): l = F.mse_loss(head(Ztr), tr[2]); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    res['JEPA_probe'] = (metrics(head(Zte), te[2]), sum(p.numel() for p in list(j.enc.parameters())+list(head.parameters())),
                         timeit(lambda x: head(torch.cat([j.z(x), te[3][:1]],1)), te[0][:1]))
    zs = j.z(te[0]); print("embedding std mean", zs.std(0).mean().item(), "(collapse if ~0)")
rows = []
for k,(m_,np_,lat) in res.items():
    for hz,(mae,rmse) in m_.items(): rows.append(dict(model=k, horizon=hz, MAE=round(mae,4), RMSE=round(rmse,4), params=np_, latency_ms=round(lat,3)))
r = pd.DataFrame(rows); r.to_csv(out, index=False); print(r.pivot(index='model', columns='horizon', values='RMSE')); print(r.groupby('model')[['params','latency_ms']].first())
