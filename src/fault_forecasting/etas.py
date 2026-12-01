"""Pinned Mizrahi inversion with bounded EM; explicit fault-kernel extension.

The extension is ours, not claimed to be upstream ETAS or a stress simulator.
Spatial anisotropy has determinant one; offspring productivity is unchanged.
"""
import copy
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar, NonlinearConstraint
from scipy.special import gammaincc, gamma
from .common import utc,inside,CONTEXT,UPSTREAM_COMMIT,upstream
from .geometry import xy,ll
from .data import completeness

upstream()
from etas.inversion import (ETASParameterCalculation, parameter_array2dict, parameter_dict2array,
                            branching_ratio, expected_aftershocks, calc_diff_to_before)

class ETASModel:
    def fit(self,events,end,geometry,max_iterations=40):
        end=utc(end);e=events[events.time.lt(end)&inside(events,CONTEXT)].copy()
        self.quality=completeness(e[e.time.ge(end-pd.Timedelta(days=3*365))].magnitude,minimum=100)
        # A conservative modeling floor is shared by every ETAS candidate.
        self.mc=max(3.,self.quality['mc'] or 3.)
        self.quality['fallback']=self.quality['mc'] is None
        if self.mc>=4:raise ValueError('Estimated completeness does not support M>=4 target')
        e=e[e.magnitude.ge(self.mc)].copy()
        if len(e)<100:raise ValueError('Insufficient ETAS training events')
        e['time']=e.time.dt.tz_localize(None);e.index=e.event_id.astype(str);e.index.name='id'
        start=max(pd.Timestamp('2005-01-01'),e.time.min()+pd.Timedelta(days=365))
        w,s,east,n=CONTEXT
        initial={'log10_mu':-5.,'log10_k0':-3.,'a':1.5,'log10_c':-2.,'omega':.25,
                 'log10_tau':3.,'log10_d':0.,'gamma':1.,'rho':1.}
        calc=ETASParameterCalculation({'catalog':e,'auxiliary_start':str(e.time.min()),
            'timewindow_start':str(start),'timewindow_end':str(end.tz_localize(None)),
            'mc':self.mc,'delta_m':.1,'coppersmith_multiplier':100,
            'shape_coords':[[s,w],[s,east],[n,east],[n,w]],'theta_0':initial,
            'fixed_parameters':{'omega':.25,'log10_tau':3.,'gamma':1.,'rho':1.}})
        np.random.seed(42);calc.prepare()
        # Parameter constraints are applied during optimization, not clipped after fitting.
        def br(x):
            a=x[1]-x[6]*x[7]
            if a>=calc.beta:return 1e6+1e3*(a-calc.beta)
            return float(branching_ratio([0,None,*x],calc.beta))
        calc.constraints.append(NonlinearConstraint(br,0,.95))
        theta=parameter_dict2array(initial);converged=False;trace=[]
        for iteration in range(max_iterations):
            calc.pij,calc.target_events,calc.source_events,calc.n_hat,calc.i_hat=calc.expectation_step(theta,self.mc-.05)
            new=calc.optimize_parameters(theta)
            diff=calc_diff_to_before(theta,new);theta=new
            trace.append({'iteration':iteration+1,'difference':float(diff),'branching_ratio':float(branching_ratio(theta,calc.beta))})
            if not np.all(np.isfinite(np.asarray([v for v in theta if v is not None],float))):raise ValueError('Nonfinite ETAS fit')
            if diff<.001:converged=True;break
        self.theta={k:(float(v) if v is not None else None) for k,v in parameter_array2dict(theta).items()}
        self.beta=float(calc.beta);self.branching_ratio=float(branching_ratio(theta,self.beta))
        if not 0<=self.branching_ratio<=.951:raise ValueError('ETAS constraint failed')
        self.fit_info={'upstream_commit':UPSTREAM_COMMIT,'iterations':len(trace),'converged':converged,
            'trace':trace,'events':len(e),'fit_end':str(end),'mc':self.mc,'branching_ratio':self.branching_ratio,
            'fixed_parameters':{'omega':.25,'log10_tau':3.,'gamma':1.,'rho':1.},
            'magnitude_caveat':'preferred reported types mixed; Mw-equivalent sensitivity required',
            'spatial_boundary':'upstream infinite-plane offspring integral; finite context checked by sensitivity'}
        self.geometry=geometry;self.ratio=1.;self.bg_weight=0.;self.width=5.;self.state_model=None
        self._make_grid()
        calc.pij,calc.target_events,calc.source_events,_,_=calc.expectation_step(theta,self.mc-.05)
        self.bg_locations=xy(calc.target_events.longitude,calc.target_events.latitude)
        self.bg_weights=calc.target_events.P_background.to_numpy()
        # Keep sparse parent-child metrics for fitting only the geometry extension.
        pairs=calc.pij.reset_index()
        a=e.loc[pairs.source_id];b=e.loc[pairs.target_id]
        self.pair_delta=xy(b.longitude,b.latitude)-xy(a.longitude,a.latitude)
        self.pair_parent=xy(a.longitude,a.latitude)
        self.pair_angle=geometry.angle(self.pair_parent)
        self.pair_mag=pairs.source_magnitude.to_numpy()
        self.pair_weight=pairs.Pij.to_numpy()
        self.background_events=calc.target_events[['time','latitude','longitude','magnitude','P_background']].copy()
        self.background_events['time']=pd.to_datetime(self.background_events.time,utc=True)
        return self

    def _make_grid(self):
        w,s,e,n=CONTEXT
        lon=np.arange(w+.0125,e,.025);lat=np.arange(s+.0125,n,.025)
        xx,yy=np.meshgrid(lon,lat)
        self.grid_ll=np.column_stack([xx.ravel(),yy.ravel()]);self.grid_xy=xy(*self.grid_ll.T)
        # Geographic cells have different area; use cosine latitude quadrature weights.
        self.grid_area=np.cos(np.deg2rad(self.grid_ll[:,1]));self.grid_area/=self.grid_area.sum()
        self.grid_dist=self.geometry.distances(self.grid_xy).min(axis=1)
        self._time_grid=np.r_[0,np.geomspace(1e-9,1e6,24000)]
        c=10**self.theta['log10_c'];tau=10**self.theta['log10_tau'];omega=self.theta['omega']
        from scipy.integrate import cumulative_trapezoid
        y=np.exp(-self._time_grid/tau)/(self._time_grid+c)**(1+omega)
        integral=cumulative_trapezoid(y,self._time_grid,initial=0)
        self.time_integral=float(integral[-1]);self._time_cdf=integral/integral[-1]

    def with_faults(self):
        out=copy.copy(self)
        self.pair_angle=self.geometry.angle(self.pair_parent)
        distances=self.geometry.distances(self.bg_locations).min(axis=1)
        def objective(z):
            weight,width=z;norm=np.sum(np.exp(-.5*(self.grid_dist/width)**2)*self.grid_area)
            density=(1-weight)+weight*np.exp(-.5*(distances/width)**2)/norm
            return -float(np.sum(self.bg_weights*np.log(density+1e-30)))
        opt=minimize(objective,[.5,5],bounds=[(0,.95),(2,20)],method='L-BFGS-B')
        out.bg_weight,out.width=map(float,opt.x)
        c=np.cos(self.pair_angle);s=np.sin(self.pair_angle)
        along=self.pair_delta[:,0]*c+self.pair_delta[:,1]*s
        across=-self.pair_delta[:,0]*s+self.pair_delta[:,1]*c
        scale=10**self.theta['log10_d']*np.exp(self.theta['gamma']*(self.pair_mag-(self.mc-.05)))
        def anisotropy(r):return float(np.sum(self.pair_weight*(1+self.theta['rho'])*np.log(along**2/r+across**2*r+scale)))
        opt_r=minimize_scalar(anisotropy,bounds=(1,6),method='bounded')
        out.ratio=float(opt_r.x) if opt_r.fun<anisotropy(1) else 1.
        out.extension_info={'background_weight':out.bg_weight,'width_km':out.width,'axis_ratio':out.ratio,
                            'fit':'training background responsibilities and parent-child responsibilities only',
                            'joint_refit':False}
        return out

    def offspring(self,magnitudes):
        p=self.theta;m=np.asarray(magnitudes)-(self.mc-.05)
        return 10**p['log10_k0']*np.exp(p['a']*m)*np.pi/self.theta['rho']*(10**p['log10_d']*np.exp(p['gamma']*m))**(-p['rho'])*self.time_integral

    def bg_probabilities(self,multipliers=None):
        density=np.exp(-.5*(self.grid_dist/self.width)**2)
        density/=np.sum(density*self.grid_area)
        prob=((1-self.bg_weight)+self.bg_weight*density)*self.grid_area
        if multipliers is not None:
            weights=self.geometry.weights(self.grid_xy)
            prob=prob*(weights@multipliers)
        return prob # unnormalized sum also controls total background rate for state extension

    def simulate(self,history,asof,n=256,seed=42,horizon=30,multipliers=None,event_cap=2000000,return_catalog=False):
        """Full branching process shared across both horizons and all output sections."""
        t=utc(asof);h=history[history.time.lt(t)&history.magnitude.ge(self.mc)&inside(history,CONTEXT)]
        rng=np.random.default_rng(seed);g=self.geometry;ns=len(g.ids)
        result=np.zeros((n,2,ns+1),int);regional=np.zeros((n,2),int)
        # Also retain M>=Mc diagnostics for catalog-based consistency checks.
        all_counts=np.zeros((n,2),int);all_space=np.zeros((n,ns+1),int);magbins=np.zeros((n,4),int)
        p=self.theta
        from etas.inversion import polygon_surface
        from shapely.geometry import Polygon
        w,s,e,north=CONTEXT
        area=polygon_surface(Polygon([[s,w],[s,e],[north,e],[north,w]]))
        prob=self.bg_probabilities(multipliers);rate=10**p['log10_mu']*area*prob.sum()
        sims=np.repeat(np.arange(n),rng.poisson(rate*horizon,size=n))
        times=rng.uniform(0,horizon,len(sims));inds=rng.choice(len(prob),len(sims),p=prob/prob.sum())
        coords=self.grid_ll[inds]+rng.uniform(-.0125,.0125,(len(sims),2));pos=xy(*coords.T)
        mags=self.mc+np.floor(rng.exponential(1/self.beta,len(sims))/.1)*.1
        # Historical offspring conditioned to fall within [asof, asof+H).
        age=(t-h.time).dt.total_seconds().to_numpy()/86400
        low=np.interp(age,self._time_grid,self._time_cdf);high=np.interp(age+horizon,self._time_grid,self._time_cdf)
        lam=self.offspring(h.magnitude.to_numpy())*(high-low)
        total=float(lam.sum());counts=rng.poisson(total,size=n)
        sid=np.repeat(np.arange(n),counts)
        parent=rng.choice(len(h),len(sid),p=lam/total) if total>0 else np.array([],int)
        def displacement(pm,pp):
            scale=10**p['log10_d']*np.exp(p['gamma']*(pm-(self.mc-.05)))
            radius=np.sqrt(scale*((1-rng.uniform(size=len(pm)))**(-1/p['rho'])-1))
            phi=rng.uniform(0,2*np.pi,len(pm));dx=radius*np.cos(phi);dy=radius*np.sin(phi)
            if self.ratio!=1:
                angle=g.angle(pp);dx=dx*np.sqrt(self.ratio);dy=dy/np.sqrt(self.ratio)
                dx,dy=dx*np.cos(angle)-dy*np.sin(angle),dx*np.sin(angle)+dy*np.cos(angle)
            return np.column_stack([dx,dy])
        if len(parent):
            delay=np.interp(rng.uniform(low[parent],high[parent]),self._time_cdf,self._time_grid)-age[parent]
            hp=xy(h.longitude,h.latitude)[parent];pm=h.magnitude.to_numpy()[parent]
            pos=np.vstack([pos,hp+displacement(pm,hp)]);times=np.r_[times,delay];sims=np.r_[sims,sid]
            mags=np.r_[mags,self.mc+np.floor(rng.exponential(1/self.beta,len(sid))/.1)*.1]
        generated=0;catalog_parts=[]
        while len(sims):
            generated+=len(sims)
            if generated>event_cap:raise RuntimeError('Simulation event cap reached; forecast invalid, never truncate silently')
            coords=ll(pos)
            if return_catalog:
                catalog_parts.append(pd.DataFrame({'simulation':sims,'days':times,'longitude':coords[:,0],'latitude':coords[:,1],'magnitude':mags}))
            in_region=(coords[:,0]>=26.5)&(coords[:,0]<29.6)&(coords[:,1]>=40.3)&(coords[:,1]<41.1)
            chosen=np.where(in_region)[0]
            if len(chosen):
                weights=g.weights(pos[chosen]);u=rng.random(len(chosen))
                section=(u[:,None]>np.cumsum(weights,axis=1)).sum(axis=1)
                np.add.at(all_space,(sims[chosen],section),1)
                np.add.at(magbins,(sims[chosen],np.clip(np.floor(mags[chosen]-self.mc).astype(int),0,3)),1)
                for j,horizon_j in enumerate([7,30]):
                    valid=times[chosen]<horizon_j;ix=chosen[valid]
                    np.add.at(all_counts[:,j],sims[ix],1)
                    valid4=valid&(mags[chosen]>=4-1e-8);ix4=chosen[valid4]
                    np.add.at(regional[:,j],sims[ix4],1);np.add.at(result[:,j,:],(sims[ix4],section[valid4]),1)
            remaining=np.maximum(0,horizon-times)
            cdf=np.interp(remaining,self._time_grid,self._time_cdf)
            children=rng.poisson(self.offspring(mags)*cdf)
            parent=np.repeat(np.arange(len(sims)),children)
            if not len(parent):break
            if generated+len(parent)>event_cap:raise RuntimeError('Simulation event cap reached')
            delay=np.interp(rng.random(len(parent))*cdf[parent],self._time_cdf,self._time_grid)
            pos=pos[parent]+displacement(mags[parent],pos[parent]);times=times[parent]+delay;sims=sims[parent]
            mags=self.mc+np.floor(rng.exponential(1/self.beta,len(parent))/.1)*.1
        return {'regional_counts':regional,'section_counts':result,'all_counts':all_counts,'spatial_counts':all_space,
                'magnitude_counts':magbins,'generated':generated,'n_simulations':n,'catalog':pd.concat(catalog_parts,ignore_index=True) if catalog_parts else None}
