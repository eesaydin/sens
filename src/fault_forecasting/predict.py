import json
from pathlib import Path
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
from .common import ROOT,utc,digest,write_json,inside
from .prepare import load_prepared
from .data import asof_catalog,covered
from .models import state_multiplier,calibrated
from .state import section_state


def predict(run,asof,prepared=None,simulations=4096,mode='retrospective_reconstruction'):
    run=Path(run);manifest=json.loads((run/'manifest.json').read_text())
    if manifest['status']!='trained':raise ValueError('Run is not completed')
    from .integrity import verify
    verify(run,prospective=mode=='prospective')
    prepared=Path(prepared or manifest['prepared']);revisions,gnss,geometry,meta=load_prepared(prepared)
    t=utc(datetime.now(timezone.utc)) if asof=='now' else utc(asof);coverage=json.loads((prepared/'coverage.json').read_text())
    end=utc(meta['coverage_end_exclusive'])
    required_end=min(t,end) if mode=='prospective' else t
    if not covered(coverage,t-pd.Timedelta(days=365),required_end):raise ValueError('Forecast requires declared complete source coverage')
    if mode=='prospective':
        if asof!='now':raise ValueError('Prospective forecasts require --date now; never backdate or invent future availability')
        if not 0<=(t-end).total_seconds()<=600:raise ValueError('Prospective source coverage must be at most ten minutes old; prepare a refreshed snapshot')
    events=asof_catalog(revisions,t,mode)
    eligible=[y for y in manifest['years'] if utc(f'{y}-01-01')<=t]
    if not eligible:raise ValueError('No model with calibration before requested time')
    year=max(eligible);models=joblib.load(run/f'fold_{year}.joblib')
    calibrators=joblib.load(run/f'calibrators_{year}.joblib')
    results=json.loads((run/'results.json').read_text());name=results['selected_candidate'];model=models[name]
    # A frozen model carries its own geometry; never silently mix mesh definitions.
    geometry=model.geometry
    multi=state_multiplier(model,events,gnss,t,mode)
    sim=model.simulate(events,t,n=simulations,seed=42,multipliers=multi)
    def probability(c):
        n=len(c);p=float(np.mean(c>0));z=1.96;den=1+z*z/n
        center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        return {'p_raw':p,'mc_interval':[max(0,center-half),min(1,center+half)],'expected_count':float(c.mean()),
                'count_interval':np.quantile(c,[.025,.975]).tolist()}
    output={'schema':'fault-v3.0','issued_at':datetime.now(timezone.utc).isoformat(),'asof':str(t),'mode':mode,
        'model':name,'fold':year,'model_sha256':digest(run/f'fold_{year}.joblib'),'prepared_sha256':digest(prepared/'manifest.json'),
        'coverage_end_exclusive':meta['coverage_end_exclusive'],'coverage_lag_seconds':max(0,(t-end).total_seconds()),'prepared':str(prepared.resolve()),'region':{},'sections':{},'simulation_count':simulations,
        'interpretation':'Experimental research forecasts; Monte Carlo intervals are sampling uncertainty, not total model uncertainty.',
        'magnitude_definition':manifest['protocol']['magnitude_definition'],'state':section_state(events,geometry,t,gnss,mode),
        'fit_info':model.fit_info}
    baseline=models['etas'];earlier=t-pd.Timedelta(days=30)
    if utc(baseline.fit_info['fit_end'])<=earlier:
        from .geometry import xy
        prior=events[events.time.lt(earlier)]
        expected=baseline.simulate(prior,earlier,n=min(simulations,2048),seed=173)
        observed=events[events.time.ge(earlier)&events.time.lt(t)&inside(events)&events.magnitude.ge(baseline.mc)]
        mass=geometry.weights(xy(observed.longitude,observed.latitude)).sum(axis=0)
        for i,item in enumerate(output['state']):
            counts=expected['spatial_counts'][:,i]
            item['etas_residual']={'magnitude_floor':baseline.mc,'observed_weighted_count_30d':float(mass[i]),
               'expected_count_30d':float(counts.mean()),'difference':float(mass[i]-counts.mean()),
               'predictive_count_interval':np.quantile(counts,[.025,.975]).tolist(),
               'reference':str(earlier),'interpretation':'departure from previously conditioned ETAS, not a stress estimate'}
    output['gnss_pairs']=[]
    unique={s['station']:s for item in output['state'] for s in item['gnss'] if s['available']}
    stations=list(unique.values())
    for i,a in enumerate(stations):
        for b in stations[i+1:]:
            output['gnss_pairs'].append({'stations':[a['station'],b['station']],
                'east_velocity_difference_mm_year':a['east_mm_velocity_year']-b['east_mm_velocity_year'],
                'north_velocity_difference_mm_year':a['north_mm_velocity_year']-b['north_mm_velocity_year'],
                'interpretation':'station velocity difference; not inverted fault slip'})
    for j,h in enumerate([7,30]):
        output['region'][str(h)]=probability(sim['regional_counts'][:,j])
        output['region'][str(h)]['p_calibrated']=float(calibrated(calibrators[(name,h)],np.array([output['region'][str(h)]['p_raw']]))[0])
    for i,sid in enumerate(geometry.ids+['off-fault']):
        output['sections'][sid]={str(h):probability(sim['section_counts'][:,j,i]) for j,h in enumerate([7,30])}
    # Snapshot write is immutable; each invocation has a unique issue timestamp.
    folder=run/'forecasts';folder.mkdir(exist_ok=True)
    filename=folder/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    write_json(filename,output)
    if mode=='prospective':
        freeze=run/'T0.json'
        if not freeze.exists():write_json(freeze,{'T0':output['issued_at'],'model_sha256':output['model_sha256'],'protocol':manifest['protocol'],'promote':False})
    return filename
