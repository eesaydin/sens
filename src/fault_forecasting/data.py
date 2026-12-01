import json
import numpy as np
import pandas as pd
from .common import ROOT, utc, inside, CONTEXT, upstream, write_json

CONVERSIONS={'MD':(1.111,-.459,2.8,7.3),'ML':(1.017,-.012,2.8,7.2),
             'MB':(1.043,-.080,4,7),'MS':(.827,1.181,4,7.7)}

def canonical(frame, retrieved_at):
    f=frame.rename(columns={'date':'time','type':'magnitude_type','eventID':'event_id'}).copy()
    for col in ['latitude','longitude','magnitude','depth']:
        f[col]=pd.to_numeric(f[col],errors='raise')
        if not np.isfinite(f[col]).all():raise ValueError('Nonfinite '+col)
    if not f.latitude.between(-90,90).all() or not f.longitude.between(-180,180).all():raise ValueError('Invalid coordinates')
    if not f.magnitude.between(-3,10).all() or not f.depth.between(-5,800).all():raise ValueError('Invalid magnitude/depth')
    # AFAD API raw event times are UTC (confirmed against 2025-04-23 09:49:10Z).
    f['time']=pd.to_datetime(f.time,format='mixed',utc=True)
    f['received_at']=utc(retrieved_at)
    f['magnitude_type']=f.get('magnitude_type',pd.Series('UNKNOWN',index=f.index)).fillna('UNKNOWN').str.upper()
    if 'event_id' not in f:raise ValueError('Source event identity is required')
    f['event_id']=f.event_id.astype(str)
    f['source']='AFAD'
    f['location_sigma_km']=np.nan
    f['mw_equivalent']=np.where(f.magnitude_type.eq('MW'),f.magnitude,np.nan)
    for typ,(a,b,lo,hi) in CONVERSIONS.items():
        m=f.magnitude_type.eq(typ)&f.magnitude.between(lo,hi)
        f.loc[m,'mw_equivalent']=a*f.loc[m,'magnitude']+b
    f['conversion_source']='Tan 2021, Table 3; only within published range; equivalent, not measured Mw'
    return f

def import_afad(extra_sources=None):
    frames=[];coverage=[]
    roots=[ROOT/'data/raw'/name for name in ['afad_historical_2004_2025','afad_evaluation_2026']]
    roots += list(extra_sources or [])
    for root in roots:
        meta=json.loads((root/'manifest.json').read_text())
        if meta['status']!='complete':raise ValueError('Incomplete source manifest')
        # Original API records, not the lossy seven-column combined CSV.
        raw=[]
        for q in meta['queries']:
            raw += json.loads((root/q['raw_file']).read_text())
            coverage.append({'start':str(utc(q['start'])),'end':str(utc(q['end_exclusive'])),
                             'source':str(root/q['raw_file']),'status':'response_complete'})
        if raw:frames.append(canonical(pd.DataFrame(raw),meta['retrieved_at']))
    revisions=pd.concat(frames,ignore_index=True).sort_values(['received_at','time'])
    return revisions,coverage

def asof_catalog(revisions, asof, mode='retrospective_reconstruction'):
    t=utc(asof)
    f=revisions[revisions.time.lt(t)].copy()
    if mode=='prospective':f=f[f.received_at.le(t)]
    elif mode!='retrospective_reconstruction':raise ValueError('Unknown availability mode')
    # Select latest revision known at this as-of time, not future revisions.
    return f.sort_values('received_at').drop_duplicates(['source','event_id'],keep='last').sort_values('time').reset_index(drop=True)

def covered(coverage,start,end):
    cursor=utc(start);end=utc(end)
    for q in sorted(coverage,key=lambda x:x['start']):
        a,b=utc(q['start']),utc(q['end'])
        if a<=cursor<b:cursor=b
        if cursor>=end:return True
    return False

def completeness(magnitudes, minimum=100, seed=42):
    """Past-only discrete GR KS screening using the pinned published ETAS code."""
    upstream()
    from etas.mc_b_est import estimate_mc, estimate_beta_tinti
    x=np.round(np.asarray(magnitudes,dtype=float),1)
    x=x[np.isfinite(x)]
    if len(x)<minimum:return {'status':'insufficient','n':len(x),'mc':None,'b':None}
    candidates=np.arange(max(1.,float(np.quantile(x,.35))),min(4.,float(x.max())-.1),.1)
    candidates=np.unique(np.round(candidates,1))
    candidates=[m for m in candidates if np.sum(x>=m-.05)>=minimum]
    if not candidates:return {'status':'insufficient_tail','n':len(x),'mc':None,'b':None}
    old=np.random.get_state();np.random.seed(seed)
    try:_,_,p,mc,beta=estimate_mc(x,np.array(candidates),.1,.1,n_samples=200)
    finally:np.random.set_state(old)
    if mc is None:return {'status':'unstable','n':len(x),'mc':None,'b':None}
    tail=x[x>=mc-.05];b=float(beta/np.log(10))
    return {'status':'estimated','n':len(tail),'mc':float(mc),'b':b,
            'b_interval':[max(0,b-1.96*b/np.sqrt(len(tail))),b+1.96*b/np.sqrt(len(tail))],
            'ks_p':float(p[-1]),'method':'Mizrahi discrete GR KS; 200 simulations; uncertainty is sampling only'}

def regional_features(events, dates):
    """V2 feature family on matched region and targets; no monthly outcome screen."""
    e=events[inside(events)].sort_values('time')
    times=e.time.astype('datetime64[ns, UTC]').astype('int64').to_numpy()/86400e9
    mags=e.magnitude.to_numpy();depth=e.depth.to_numpy()
    rows=[]
    for t in pd.DatetimeIndex(dates):
        day=utc(t).value/86400e9;row=[]
        for h in [1,3,7,14,30,90]:
            a,b=np.searchsorted(times,[day-h,day])
            m=mags[a:b]
            # Exact original v2 regional feature order: six summed channels,
            # maximum magnitude and active days, at each of six lookback windows.
            sums=[np.sum(m<2),np.sum((m>=2)&(m<3)),np.sum(m>=3),np.power(10.,4.8+1.5*m).sum(),len(m),np.sum(m>=4)]
            row += np.log1p(sums).tolist()+[float(max(0,m.max())) if len(m) else 0,
                     float(np.log1p(len(np.unique(np.floor(times[a:b])))))]
        rows.append(row)
    return np.asarray(rows)

def labels(events,dates,horizon):
    e=events[inside(events)&events.magnitude.ge(4)]
    times=np.sort(e.time.astype('datetime64[ns, UTC]').astype('int64').to_numpy())
    t=pd.DatetimeIndex(dates).as_unit('ns').asi8
    return (np.searchsorted(times,t+horizon*86400_000_000_000)-np.searchsorted(times,t)).astype(int)
