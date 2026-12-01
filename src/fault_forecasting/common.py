import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_COMMIT = '097f08b69a4f06f9c38d14799dedfbd4543144e3'
REGION = (26.5, 40.3, 29.6, 41.1)
CONTEXT = (26.0, 39.8, 30.2, 41.6)

def utc(value):
    return pd.Timestamp(value).tz_localize('UTC') if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value).tz_convert('UTC')

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [clean(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (pd.Timestamp, Path)): return str(value)
    return value

def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False))

def inside(frame, bounds=REGION):
    w,s,e,n = bounds
    return frame.longitude.ge(w) & frame.longitude.lt(e) & frame.latitude.ge(s) & frame.latitude.lt(n)

@lru_cache(maxsize=1)
def upstream():
    import sys
    vendor = ROOT/'vendor/etas'
    lock=json.loads((ROOT/'vendor/etas-lock.json').read_text())
    if lock['commit']!=UPSTREAM_COMMIT:raise ValueError('ETAS commit lock mismatch')
    for name,expected in lock['hashes'].items():
        if digest(vendor/name)!=expected:raise ValueError('ETAS source checksum mismatch: '+name)
    sys.path.insert(0, str(vendor)) if str(vendor) not in sys.path else None
    return vendor
