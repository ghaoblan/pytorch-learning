import sys, glob, os, numpy as np, pandas as pd
from pyulog import ULog
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src,'*.ulg'))):
    lid = os.path.basename(f)[:8]; u = ULog(f)
    g = lambda n: [x for x in u.data_list if x.name==n and x.multi_id==0]
    sc = g('sensor_combined')[0].data
    t = sc['timestamp']/1000.0
    df = pd.DataFrame({'timestamp_ms':t, **{c: sc[k] for c,k in zip(['ax','ay','az','gx','gy','gz'],
        ['accelerometer_m_s2[0]','accelerometer_m_s2[1]','accelerometer_m_s2[2]','gyro_rad[0]','gyro_rad[1]','gyro_rad[2]'])}})
    df = df.replace([np.inf,-np.inf],np.nan).dropna().sort_values('timestamp_ms').drop_duplicates('timestamp_ms')
    raw_hz = 1000/np.median(np.diff(df.timestamp_ms.values))
    grid = np.arange(df.timestamp_ms.iloc[0], df.timestamp_ms.iloc[-1], 5.0)      # uniform 200 Hz
    out = pd.DataFrame({'timestamp_ms': grid})
    for c in ['ax','ay','az','gx','gy','gz']: out[c] = np.interp(grid, df.timestamp_ms.values, df[c].values)
    am = g('actuator_motors'); has_m = bool(am)
    if has_m:
        md = am[0].data; mo = pd.DataFrame({'timestamp_ms': md['timestamp']/1000.0, **{f'motor{i}': md[f'control[{i}]'] for i in range(4)}}).dropna().sort_values('timestamp_ms')
        out = pd.merge_asof(out, mo, on='timestamp_ms', direction='backward').dropna()
    out['timestamp_ms'] = (out.timestamp_ms - out.timestamp_ms.iloc[0]).round(3)
    out.to_csv(os.path.join(dst, lid+'.csv'), index=False, float_format='%.6g')
    print(lid, 'raw_hz %.0f'%raw_hz, 'rows', len(out), 'sec %.0f'%(out.timestamp_ms.iloc[-1]/1000), 'motors', has_m, 'max|a|%.1f'%out[['ax','ay','az']].abs().max().max(), flush=True)
