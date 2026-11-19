#!/usr/bin/env python3
"""Convert BubbleSH real orthonormal SH coefficients to fixed-order OBJ meshes."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from spherepar.bubblesh import mesh_from_coefficients

def write_obj(coefficients, path):
    vertices,faces,_=mesh_from_coefficients(coefficients)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    trimesh.Trimesh(vertices=vertices,faces=faces,process=False).export(path)

def coefficients_at(manifest_path, config, bubble, time_ms):
    mp=Path(manifest_path).expanduser().resolve(); manifest=json.loads(mp.read_text())
    if config not in manifest['configurations']: raise KeyError(f'unknown configuration: {config}')
    info=manifest['configurations'][config]; z=np.load(mp.parent/info['cache'])
    matches=np.flatnonzero((z['time_ms']==int(time_ms)) & (z['segment_ids']>=0))
    matches=[i for i in matches if any(int(seg['segment_id'])==int(z['segment_ids'][i]) and int(seg['bubble'])==int(bubble) for seg in info['segments'])]
    if len(matches)!=1: raise ValueError(f'expected one frame for {config}, bubble {bubble}, time {time_ms} ms; found {len(matches)}')
    i=matches[0]
    if not z['validity'][i]: raise ValueError(f'frame {config}/{bubble}/{time_ms} ms is screened out')
    return z['coefficients'][i]

def main():
    p=argparse.ArgumentParser(description='Write one BubbleSH frame to the fixed-order level-3 OBJ template.')
    p.add_argument('output_obj'); p.add_argument('--coefficients',help='NPY file containing one 225-vector')
    p.add_argument('--manifest',default=str(Path.home()/'Documents/temp/bubblesh/bubblesh_manifest.json'))
    p.add_argument('--config'); p.add_argument('--bubble',type=int); p.add_argument('--time-ms',type=int)
    a=p.parse_args()
    if a.coefficients:
        c=np.load(a.coefficients)
        if c.ndim!=1: p.error('--coefficients must contain one coefficient vector')
    else:
        if a.config is None or a.bubble is None or a.time_ms is None: p.error('provide --coefficients or all of --config, --bubble, and --time-ms')
        c=coefficients_at(a.manifest,a.config,a.bubble,a.time_ms)
    write_obj(c,a.output_obj)
if __name__=='__main__': main()
