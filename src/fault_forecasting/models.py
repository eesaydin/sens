import copy
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from .common import utc,inside,REGION
from .geometry import xy
from .state import gnss_state
from .data import completeness
from functools import lru_cache

@lru_cache(maxsize=4096)
def _past_completeness(magnitudes):
    return completeness(magnitudes)


def fit_matched(x,y,name='logistic'):
    if len(np.unique(y))<2:return float(np.mean(y))
    if name=='logistic':model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,random_state=42))
    else:model=HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=100,learning_rate=.07,l2_regularization=10,min_samples_leaf=50,early_stopping=False,random_state=42)
    return model.fit(x,y)

def predict_matched(model,x):
    return np.full(len(x),model) if isinstance(model,float) else model.predict_proba(x)[:,1]

def fit_calibration(p,y):
    if len(np.unique(y))<2:return None
    p=np.clip(p,1e-5,1-1e-5)
    return LogisticRegression(C=1,max_iter=200).fit(np.log(p/(1-p)).reshape(-1,1),y)

def calibrated(model,p):
    if model is None:return np.asarray(p)
    p=np.clip(p,1e-5,1-1e-5)
    return model.predict_proba(np.log(p/(1-p)).reshape(-1,1))[:,1]


def state_features(events,geometry,asof,gnss=None,use_gnss=True,mode='retrospective_reconstruction'):
    t=utc(asof);f=events[events.time.lt(t)&events.time.ge(t-pd.Timedelta(days=365))&inside(events)]
    if mode=='prospective':f=f[f.received_at.le(t)]
    mc=_past_completeness(tuple(np.round(f.magnitude.to_numpy(),1)))
    usable=mc['status']=='estimated'
    f=f[f.magnitude.ge(mc['mc'])] if usable else f.iloc[:0]
    points=xy(f.longitude,f.latitude);w=geometry.weights(points)
    nsec=len(geometry.ids)+1;rows=np.zeros((nsec,11));rows[:,10]=int(usable)
    ages=(t-f.time).dt.total_seconds().to_numpy()/86400
    for j,h in enumerate([30,90,365]):rows[:,j]=np.log1p(w[ages<=h].sum(axis=0))
    rows[:,3]=rows[:,0]-rows[:,2]*30/365
    for j,mask in enumerate([ages<=30,ages<=365]):
        mass=w[mask].sum(axis=0)
        rows[:,4+j]=np.divide(w[mask].T@f.depth.to_numpy()[mask],mass,out=np.zeros(nsec),where=mass>0)
    # Migration is measured along local fault strike, not arbitrary geographic grid direction.
    for i in range(nsec-1):
        projected=(points-geometry.centers[i])@np.array([np.cos(geometry.angles[i]),np.sin(geometry.angles[i])])
        for sign,mask in [(1,ages<=30),(-1,(ages>30)&(ages<=90))]:
            if w[mask,i].sum()>1:rows[i,6]+=sign*np.average(projected[mask],weights=w[mask,i])
    if use_gnss and gnss is not None:
        stations=[s for s in gnss_state(gnss,t,mode) if s['available']]
        for i in range(nsec-1):
            near=[s for s in stations if np.linalg.norm(xy([s['longitude']],[s['latitude']])[0]-geometry.centers[i])<=100]
            if near:
                rows[i,7]=np.mean([s['east_mm_velocity_year'] for s in near])
                rows[i,8]=np.mean([s['north_mm_velocity_year'] for s in near]);rows[i,9]=1
    return rows


def fit_state(model,events,gnss,fit_end,use_gnss=True):
    out=copy.copy(model);g=model.geometry;end=utc(fit_end)
    refs=pd.date_range(utc('2009-01-01'),end-pd.Timedelta(days=30),freq='30D')
    bg=model.background_events
    obs=bg[inside(bg)];weights=g.weights(xy(obs.longitude,obs.latitude))*obs.P_background.to_numpy()[:,None]
    duration=max((end-utc('2005-01-01')).days,1)
    baseline=np.maximum(weights.sum(axis=0)/duration*30,.005)
    x=[];y=[]
    for t in refs:
        mask=obs.time.ge(t)&obs.time.lt(t+pd.Timedelta(days=30))
        x.append(state_features(events,g,t,gnss,use_gnss))
        y.append(weights[mask].sum(axis=0)/baseline)
    if not x:out.state_model=None;return out
    x=np.concatenate(x);y=np.concatenate(y)
    out.state_model=make_pipeline(StandardScaler(),PoissonRegressor(alpha=10,max_iter=400))
    out.state_model.fit(x,y)
    out.state_gnss=use_gnss
    out.state_fit_info={'n_rows':len(y),'alpha':10,'target':'next 30d background-responsibility count / training background rate',
                        'gnss_rows':int(x[:,9].sum()),'completeness_available_rows':int(x[:,10].sum()),'features':['count30','count90','count365','rate_change','depth30','depth365','migration','east_velocity','north_velocity','gnss_available','completeness_available']}
    return out


def state_multiplier(model,events,gnss,asof,mode='retrospective_reconstruction'):
    if model.state_model is None:return None
    x=state_features(events,model.geometry,asof,gnss,model.state_gnss,mode)
    # A fixed bounded link prevents unsupported runaway background extrapolation.
    return np.clip(model.state_model.predict(x),.25,4.)
