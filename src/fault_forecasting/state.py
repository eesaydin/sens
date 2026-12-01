import json
import numpy as np
import pandas as pd
from scipy.stats import linregress
from .common import utc,inside
from .geometry import xy
from .data import completeness


def read_gnss(folder):
    ledger=json.loads((folder/'sources.json').read_text());frames=[]
    for filename,meta in ledger.items():
        if not filename.endswith('.tenv3') or meta['status']!='complete':continue
        f=pd.read_csv(folder/filename,sep=r'\s+')
        f['time']=pd.to_datetime(f['__MJD'],unit='D',origin='1858-11-17',utc=True)
        f['received_at']=utc(meta['retrieved_at'])
        f['longitude']=((f['_longitude(deg)']+180)%360)-180
        f['latitude']=f['_latitude(deg)']
        # Integer offsets can change: reconstruct absolute local coordinates first.
        f['east_mm']=(f['_e0(m)']+f['__east(m)'])*1000
        f['north_mm']=(f['____n0(m)']+f['_north(m)'])*1000
        f['up_mm']=(f['u0(m)']+f['____up(m)'])*1000
        frames.append(f[['site','time','received_at','longitude','latitude','east_mm','north_mm','up_mm','sig_e(m)','sig_n(m)']])
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def gnss_state(gnss,asof,mode='retrospective_reconstruction'):
    if gnss.empty:return []
    t=utc(asof);f=gnss[gnss.time.lt(t)].copy()
    if mode=='prospective':f=f[f.received_at.le(t)]
    else:f=f[f.time.le(t-pd.Timedelta(days=14))] # assumed final-product latency; not historical arrival proof
    result=[]
    for station,g in f.groupby('site'):
        g=g.drop_duplicates('time').sort_values('time');recent=g[g.time.ge(t-pd.Timedelta(days=90))]
        age=(t-g.time.max()).total_seconds()/86400;coverage=recent.time.nunique()/90
        item={'station':station,'age_days':age,'coverage_90d':coverage,'longitude':float(g.longitude.iloc[-1]),
              'latitude':float(g.latitude.iloc[-1]),'available':coverage>=.8 and age<=30,
              'status':'güncel ölçüm yetersiz','mode':mode,'last_observation':str(g.time.max())}
        if item['available']:
            item['status']='gözlenen istasyon hareketi; fay kilitlenmesi ölçümü değildir'
            day=(recent.time-t).dt.total_seconds().to_numpy()/86400
            for col in ['east_mm','north_mm','up_mm']:
                y=recent[col].to_numpy();fit=linregress(day,y)
                stderr=float(fit.stderr) if np.isfinite(fit.stderr) else 0.
                residual=y-(fit.intercept+fit.slope*day)
                # Keep discontinuity flag rather than describing equipment jumps as tectonics.
                item[col+'_velocity_year']=fit.slope*365.25
                item[col+'_interval_year']=[(fit.slope-1.96*stderr)*365.25,(fit.slope+1.96*stderr)*365.25]
                item[col+'_jump_flag']=bool(np.any(np.abs(np.diff(y))>max(10,6*np.std(residual))))
            if item['east_mm_jump_flag'] or item['north_mm_jump_flag']:
                item['available']=False;item['status']='süreksizlik var; tektonik yorum için kullanılamaz'
        result.append(item)
    return result


def section_state(events,geometry,asof,gnss=None,mode='retrospective_reconstruction',sigma=5,with_mc=True):
    t=utc(asof);past=events[events.time.lt(t)&inside(events)].copy()
    if mode=='prospective':past=past[past.received_at.le(t)]
    loc=xy(past.longitude,past.latitude);weights=geometry.weights(loc,sigma)
    stations=gnss_state(gnss,t,mode) if gnss is not None else []
    result=[]
    for i,sid in enumerate(geometry.ids):
        item={'id':sid,'windows':{},'gnss':[],'evidence':'catalog and station observations; not mechanical stress'}
        for h in [30,90,365]:
            mask=past.time.ge(t-pd.Timedelta(days=h)).to_numpy();w=weights[mask,i]
            f=past.loc[mask];n=float(w.sum())
            item['windows'][str(h)]={'weighted_count':n,'effective_n':float(n*n/np.sum(w*w)) if n else 0,
                'mean_depth_km':float(np.average(f.depth,weights=w)) if n>.01 else None,
                'along_fault_x_km':float(np.average((loc[mask]-geometry.centers[i])@np.array([np.cos(geometry.angles[i]),np.sin(geometry.angles[i])]),weights=w)) if n>.01 else None}
        # Estimate GR only for a sufficiently populated high-association past sample.
        selected=past[past.time.ge(t-pd.Timedelta(days=365))&(weights[:,i]>=.25)]
        item['completeness']=completeness(selected.magnitude) if with_mc else {'status':'not_computed'}
        item['small_event_indicators_available']=item['completeness']['status']=='estimated'
        item['count_interpretation']='Raw observed counts; detection changes may dominate when completeness is unavailable.'
        for station in stations:
            distance=float(np.linalg.norm(xy([station['longitude']],[station['latitude']])[0]-geometry.centers[i]))
            if distance<=100:item['gnss'].append({**station,'distance_km':distance})
        item['gnss']=sorted(item['gnss'],key=lambda x:x['distance_km'])[:4]
        item['literature']={'source_id':'TRCF045','slip_rate_mm_year_range':[geometry.properties['srmin'],geometry.properties['srmax']],
                             'interpretation':'parent-source literature range, not a measured current section slip rate',
                             'url':'https://seismofaults.eu/efsm20documentation'}
        result.append(item)
    return result
