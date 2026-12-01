import json
import numpy as np
import shapely
from shapely.geometry import shape,box,LineString,mapping,Point
from shapely.ops import transform,substring
from pyproj import Transformer
from .common import REGION,write_json

TO_XY=Transformer.from_crs('EPSG:4326','EPSG:32635',always_xy=True)
TO_LL=Transformer.from_crs('EPSG:32635','EPSG:4326',always_xy=True)

def xy(lon,lat):
    x,y=TO_XY.transform(lon,lat)
    return np.column_stack([np.asarray(x)/1000,np.asarray(y)/1000])

def ll(points):
    return np.column_stack(TO_LL.transform(np.asarray(points)[:,0]*1000,np.asarray(points)[:,1]*1000))

def project(line):
    return transform(lambda x,y,z=None:(np.asarray(TO_XY.transform(x,y)[0])/1000,np.asarray(TO_XY.transform(x,y)[1])/1000),line)

class FaultGeometry:
    def __init__(self,features,section_km=10,shift_km=0):
        main=next(f for f in features['features'] if f['properties']['idfs']=='TRCF045')
        self.properties=main['properties'];self.section_km=section_km;self.sigma=5.;self.detailed_lines=[]
        clipped=shape(main['geometry']).intersection(box(*REGION))
        lines=list(clipped.geoms) if hasattr(clipped,'geoms') else [clipped]
        lines=sorted(lines,key=lambda g:g.bounds[0])
        self.lines=[]
        for line in lines:
            line=project(line)
            coords=list(line.coords)
            if coords[0][0]>coords[-1][0]:line=LineString(coords[::-1])
            if shift_km:line=shapely.affinity.translate(line,yoff=shift_km)
            for start in np.arange(0,line.length,section_km):
                self.lines.append(substring(line,float(start),min(float(start+section_km),line.length)))
        self.centers=np.array([[g.interpolate(.5,normalized=True).x,g.interpolate(.5,normalized=True).y] for g in self.lines])
        self.ids=[f'MMF-P{i:02d}' for i in range(len(self.lines))]
        self.angles=np.array([np.arctan2(g.coords[-1][1]-g.coords[0][1],g.coords[-1][0]-g.coords[0][0]) for g in self.lines])

    def distances(self,points):
        p=shapely.points(np.asarray(points))
        return np.column_stack([shapely.distance(p,line) for line in self.lines])

    def weights(self,points,sigma=None):
        sigma=self.sigma if sigma is None else sigma
        d=self.distances(points);s=np.asarray(sigma)
        if s.ndim: s=s[:,None]
        if np.any(s<=0):raise ValueError('Location sigma must be positive')
        raw=np.exp(-.5*(d/s)**2)
        # Fixed off-fault component ensures distant observations are not forced onto a fault.
        raw=np.column_stack([raw,np.full(len(d),.2)])
        return raw/raw.sum(axis=1,keepdims=True)

    def angle(self,points):
        d=self.distances(points);angles=self.angles[d.argmin(axis=1)].copy()
        if self.detailed_lines and len(points):
            if not hasattr(self,'_detail_tree'):self._detail_tree=shapely.STRtree(self.detailed_lines)
            pts=shapely.points(np.asarray(points));indices,distances=self._detail_tree.query_nearest(pts,return_distance=True,all_matches=False)
            mask=distances<=5;source=indices[0,mask];selected=np.array(self.detailed_lines,dtype=object)[indices[1,mask]]
            position=shapely.line_locate_point(selected,pts[source])
            a=shapely.line_interpolate_point(selected,np.maximum(0,position-.1))
            b=shapely.line_interpolate_point(selected,np.minimum(shapely.length(selected),position+.1))
            angles[source]=np.arctan2(shapely.get_y(b)-shapely.get_y(a),shapely.get_x(b)-shapely.get_x(a))
        return angles

    def export(self,path):
        features=[]
        for i,g in enumerate(self.lines):
            features.append({'type':'Feature','properties':{'id':self.ids[i],'kind':'computational section, not rupture segment',
                             'length_km':g.length,'source_id':'TRCF045'},
                             'geometry':mapping(LineString(ll(np.array(g.coords))))})
        write_json(path,{'type':'FeatureCollection','features':features})

def ipgp_features(folder,geometry):
    import shapefile
    reader=shapefile.Reader(str(folder/'faults_latlon'))
    features=[];lines=[]
    for rec in reader.iterShapeRecords():
        g=shape(rec.shape.__geo_interface__)
        features.append({'type':'Feature','properties':{'source_id':int(rec.record[0])},'geometry':mapping(g)})
        lines.append(project(g))
    union=shapely.union_all(lines)
    samples=np.concatenate([np.array([g.interpolate(x,normalized=True).coords[0] for x in np.linspace(0,1,11)]) for g in geometry.lines])
    distances=shapely.distance(shapely.points(samples),union)
    return {'type':'FeatureCollection','features':features},{'n_traces':len(lines),
        'efsm_to_ipgp_distance_km':{'median':float(np.median(distances)),'p95':float(np.quantile(distances,.95)),'max':float(max(distances))},
        'interpretation':'Different source resolutions; no silent snapping; IPGP trace/bathymetry relative uncertainty ~150 m is not event uncertainty.'}
