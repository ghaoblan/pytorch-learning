import sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, os
torch.set_num_threads(8)
out = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(',')]
L = os.path.expanduser('~/jepa_work/logs/'); 
TRAIN = {'orig': os.path.expanduser('~/blockfit/sensor_log_clean.csv'), '1290c465': L+'1290c465.csv', '7d3e4b74': L+'7d3e4b74.csv', 'bab57fa5': L+'bab57fa5.csv'}
TEST = {'9b1dd6ad_CODEV': L+'9b1dd6ad.csv', '3385d325_H7MINI': L+'3385d325.csv', 'd8518545_HKUST': L+'d8518545.csv', 'e13491e2_X25(102Hz->200)': L+'e13491e2.csv'}
sig = ['ax','ay','az','gx','gy','gz']; mot = ['motor0','motor1','motor2','motor3']
def load(p):
    df = pd.read_csv(p); a = np.sqrt((df[['ax','ay','az']].values**2).sum(1))
    act = pd.Series(a).rolling(200, center=True, min_periods=50).std().values > 0.15   # 1 s activity
    fly = np.where(act)[0]; df = df.iloc[fly[0]:fly[-1]+1]
    X = df[sig].values.astype(np.float32); return X, np.zeros((len(X),4), np.float32)   # IMU-only: motor inputs zeroed
raw = {k: load(v) for k,v in {**TRAIN, **TEST}.items()}
CAL = 6000  # first 30 s of each flight calibrates per-log mean/std
stats = {k: (raw[k][0][:CAL].mean(0), raw[k][0][:CAL].std(0)+1e-6) for k in raw}
K = 9; ker = np.ones(K)/K
W, FW, HS = 64, 40, [10,20,40]
def windows(name, stride):
    X, U = raw[name]; mu, sd = stats[name]; Xr = (X-mu)/sd
    Xs = np.stack([np.convolve(np.pad(Xr[:,c],(K//2,K//2),mode='edge'), ker, mode='valid') for c in range(6)],1).astype(np.float32)
    idx = np.arange(W if name in TRAIN else CAL+W, len(Xr)-FW, stride)
    past = np.stack([Xr[i-W:i] for i in idx]); fut = np.stack([Xr[i:i+FW] for i in idx])
    ys = np.stack([Xs[i+h-1] for i in idx for h in HS]).reshape(len(idx),-1); yr = np.stack([Xr[i+h-1] for i in idx for h in HS]).reshape(len(idx),-1)
    return [torch.tensor(v) for v in (past, fut, ys, U[idx-1], yr)]
trs = [windows(k,4) for k in TRAIN]; tr = [torch.cat([t[i] for t in trs]) for i in range(5)]
tes = {k: windows(k,2) for k in TEST}
print("train windows", len(tr[0]), {k: len(v[0]) for k,v in tes.items()}, flush=True)
def metrics(pred, y):
    e = (pred-y).reshape(len(y),len(HS),6); v = y.reshape(len(y),len(HS),6)
    return {f"{HS[k]*5}ms": (e[:,k].pow(2).mean().sqrt().item(), 1-(e[:,k].pow(2).sum()/((v[:,k]-v[:,k].mean(0))**2).sum()).item()) for k in range(len(HS))}
def auroc(a, b):
    s = torch.cat([a,b]); r = s.argsort().argsort().float()+1
    return ((r[len(a):].sum() - len(b)*(len(b)+1)/2)/(len(a)*len(b))).item()
def train(fwd, params, epochs, lr=2e-3, bs=256, ema=None):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4); N = len(tr[0])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs*(N//bs))
    for ep in range(epochs):
        perm = torch.randperm(N)
        for s in range(N//bs):
            ix = perm[s*bs:(s+1)*bs]; loss = fwd([t[ix] for t in tr]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ema: ema()
class GRU(nn.Module):
    def __init__(s,h=64): super().__init__(); s.g = nn.GRU(10,h,batch_first=True); s.o = nn.Linear(h,18)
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
    def latent_err(s,p,u,f):
        with torch.no_grad(): return (s.pred(torch.cat([s.z(p),u],1)) - s.tgt(f.transpose(1,2))).abs().mean(1)
    def loss(s,b):
        z = s.z(b[0]); pz = s.pred(torch.cat([z,b[3]],1))
        with torch.no_grad(): t = s.tgt(b[1].transpose(1,2))
        return F.smooth_l1_loss(pz,t) + F.relu(1-torch.sqrt(z.var(0)+1e-4)).mean()
def faults(fut, yr, g):
    N = len(fut); t = torch.arange(FW).float(); out = {}
    ph = torch.rand(N,1,generator=g)*6.28; vib = torch.zeros(N,FW,6); vib[:,:,:3] = torch.sin(2*3.1416*40*t/200+ph)[:,:,None]
    bias = torch.zeros(N,FW,6); bias[:,:,3:] = 1.5
    stuck = torch.zeros(N,FW,6); stuck[:,:,2] = fut[:,:1,2]-fut[:,:,2]
    for name,d in (('vibration40Hz',vib),('gyro_bias',bias),('az_stuck',stuck)):
        yc = yr.clone().reshape(N,len(HS),6)
        for k,h in enumerate(HS): yc[:,k] += d[:,h-1]
        out[name] = (fut+d, yc.reshape(N,-1))
    return out
rows = []
for seed in seeds:
    torch.manual_seed(seed); print("seed", seed, flush=True)
    models = {}
    f = lambda p,u: torch.cat([p.flatten(1),u,torch.ones(len(p),1)],1); A = f(tr[0],tr[3])
    w = torch.linalg.solve(A.T@A + torch.eye(A.shape[1]), A.T@tr[2]); models['ridge_AR'] = lambda p,u: f(p,u)@w
    gru = GRU(); train(lambda b: F.mse_loss(gru(b[0],b[3]), b[2]), gru.parameters(), 8); gru.eval(); models['GRU64'] = gru
    j = JEPA(); train(j.loss, [p for p in j.parameters() if p.requires_grad], 12, ema=j.ema); j.eval()
    with torch.no_grad(): Ztr = torch.cat([j.z(tr[0]), tr[3]],1)
    head = nn.Linear(D+4,18); o = torch.optim.Adam(head.parameters(),1e-2)
    for _ in range(400): l = F.mse_loss(head(Ztr), tr[2]); o.zero_grad(); l.backward(); o.step()
    models['JEPA_probe'] = lambda p,u: head(torch.cat([j.z(p),u],1)); models['last_value'] = lambda p,u: p[:,-1].repeat(1,3)
    with torch.no_grad():
        for tn, te in tes.items():
            for name,m in models.items():
                for hz,(rmse,r2) in metrics(m(te[0],te[3]), te[2]).items(): rows.append(dict(seed=seed, test=tn, task='forecast', model=name, item=hz, RMSE=rmse, R2=r2))
            flt = faults(te[1], te[4], torch.Generator().manual_seed(seed+100))
            base = {n: (m(te[0],te[3])-te[4]).abs().mean(1) for n,m in models.items()}; bj = j.latent_err(te[0],te[3],te[1])
            for fn,(fc,yc) in flt.items():
                for n,m in models.items(): rows.append(dict(seed=seed, test=tn, task='anomaly', model=n, item=fn, AUROC=auroc(base[n], (m(te[0],te[3])-yc).abs().mean(1))))
                rows.append(dict(seed=seed, test=tn, task='anomaly', model='JEPA_latent', item=fn, AUROC=auroc(bj, j.latent_err(te[0],te[3],fc))))
r = pd.DataFrame(rows); r.to_csv(out, index=False)
pd.set_option('display.width',200)
print(r[r.task=='forecast'].pivot_table(index=['test','model'], columns='item', values='R2', aggfunc='mean').round(3))
print(r[r.task=='anomaly'].pivot_table(index=['test','model'], columns='item', values='AUROC', aggfunc='mean').round(3))
print(r[r.task=='forecast'].groupby(['model','item']).R2.agg(['mean','std']).round(3))
