"""Freeze and verify experiment artifacts before loading models or issuing forecasts."""
import json
from pathlib import Path
from datetime import datetime, timezone
from .common import ROOT, digest, write_json

def seal(run):
    run=Path(run)
    files=list(run.glob('*.joblib'))+[run/'manifest.json',run/'source.zip',run/'predictions.csv']
    record={'sealed_at':datetime.now(timezone.utc).isoformat(),
            'hashes':{p.name:digest(p) for p in files}}
    target=run/'artifacts.json'
    if target.exists():
        verify(run)
    else:write_json(target,record)
    return target

def verify(run,prospective=False):
    run=Path(run);record=json.loads((run/'artifacts.json').read_text())
    for name,expected in record['hashes'].items():
        if digest(run/name)!=expected:raise ValueError('Frozen artifact changed: '+name)
    manifest=json.loads((run/'manifest.json').read_text())
    if digest(Path(manifest['prepared'])/'manifest.json')!=manifest['prepared_sha256']:
        raise ValueError('Training data manifest changed')
    if prospective:
        for name,expected in manifest['source_hashes'].items():
            if Path(name).name in {'common.py','data.py','etas.py','models.py','geometry.py','state.py','predict.py','integrity.py'}:
                if digest(ROOT/name)!=expected:raise ValueError('Forecast implementation changed; freeze a new experiment: '+name)
    return record
