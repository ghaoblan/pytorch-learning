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

def tpr_at_fpr(neg, pos, fpr=0.05):
    thr = torch.quantile(neg, 1-fpr); return (pos > thr).float().mean().item()
def stat_feat(f):  # whole-window hand-crafted features: per-channel mean, std, mean|diff|
    return torch.cat([f.mean(1), f.std(1), (f[:,1:]-f[:,:-1]).abs().mean(1)], 1)
Ftr = stat_feat(tr[1]); fmu, fsd = Ftr.mean(0), Ftr.std(0)+1e-6
def stat_score(f): return ((stat_feat(f)-fmu)/fsd).abs().mean(1)
SEV = {'gyro_bias': [0.25,0.5,1,2], 'vibration40Hz': [0.25,0.5,1,2], 'noise_up': [0.25,0.5,1,2],
       'gain_drift_ax': [0.1,0.25,0.5,1.0], 'az_stuck': [1], 'gx_stuck': [1], 'az_dropout': [1]}
def make_fault(kind, sev, fut, g):
    N = len(fut); t = torch.arange(FW).float(); d = torch.zeros(N,FW,6)
    if kind == 'gyro_bias': d[:,:,3:] = sev
    elif kind == 'vibration40Hz': ph = torch.rand(N,1,generator=g)*6.28; d[:,:,:3] = (sev*torch.sin(2*3.1416*40*t/200+ph))[:,:,None]
    elif kind == 'noise_up': d = sev*torch.randn(N,FW,6,generator=g)
    elif kind == 'gain_drift_ax': d[:,:,0] = sev*fut[:,:,0]
    elif kind == 'az_stuck': d[:,:,2] = fut[:,:1,2]-fut[:,:,2]
    elif kind == 'gx_stuck': d[:,:,3] = fut[:,:1,3]-fut[:,:,3]
    elif kind == 'az_dropout': d[:,:,2] = -fut[:,:,2]
    return d
rows = []
for seed in seeds:
    torch.manual_seed(seed); print("seed", seed, flush=True)
    models = {}
    f = lambda p,u: torch.cat([p.flatten(1),u,torch.ones(len(p),1)],1); A = f(tr[0],tr[3])
    w = torch.linalg.solve(A.T@A + torch.eye(A.shape[1]), A.T@tr[2]); models['ridge_AR'] = lambda p,u: f(p,u)@w
    gru = GRU(); train(lambda b: F.mse_loss(gru(b[0],b[3]), b[2]), gru.parameters(), 8); gru.eval(); models['GRU64'] = gru
    j = JEPA(); train(j.loss, [p for p in j.parameters() if p.requires_grad], 12, ema=j.ema); j.eval()
    with torch.no_grad():
        for tn, te in tes.items():
            g = torch.Generator().manual_seed(seed+100)
            clean = {n: (m(te[0],te[3])-te[4]).abs().mean(1) for n,m in models.items()}
            clean['JEPA_latent'] = j.latent_err(te[0],te[3],te[1]); clean['stat_zscore'] = stat_score(te[1])
            for kind, sevs in SEV.items():
                for sev in sevs:
                    d = make_fault(kind, sev, te[1], g); fc = te[1]+d
                    yc = te[4].clone().reshape(len(fc),len(HS),6)
                    for k,h in enumerate(HS): yc[:,k] += d[:,h-1]
                    yc = yc.reshape(len(fc),-1)
                    pos = {n: (m(te[0],te[3])-yc).abs().mean(1) for n,m in models.items()}
                    pos['JEPA_latent'] = j.latent_err(te[0],te[3],fc); pos['stat_zscore'] = stat_score(fc)
                    for n in clean: rows.append(dict(seed=seed, test=tn, fault=kind, severity=sev, detector=n, AUROC=auroc(clean[n],pos[n]), TPR_at_5FPR=tpr_at_fpr(clean[n],pos[n])))
r = pd.DataFrame(rows); r.to_csv(out, index=False); pd.set_option('display.width',220); pd.set_option('display.max_rows',200)
for met in ('AUROC','TPR_at_5FPR'):
    print(met); print(r.pivot_table(index=['fault','severity'], columns='detector', values=met, aggfunc='mean').round(2))
print('per test log, mean AUROC over all faults/severities'); print(r.pivot_table(index='test', columns='detector', values='AUROC', aggfunc='mean').round(2))
print('overall'); print(r.groupby('detector')[['AUROC','TPR_at_5FPR']].agg(['mean','std']).round(3))
