import sys, glob
from pyulog import ULog
for f in sorted(glob.glob(sys.argv[1]+'/*.ulg')):
    try:
        u=ULog(f); names={d.name:len(d.data['timestamp']) for d in u.data_list if d.multi_id==0}
        errs=[(m.log_level_str(),m.message[:70]) for m in u.logged_messages if m.log_level<=4]
        print(f.split('/')[-1][:8], 'sc',names.get('sensor_combined'),'am',names.get('actuator_motors'),'imu',names.get('vehicle_imu'),'errs',len(errs), errs[:4])
    except Exception as e: print(f, 'ERR', e)
