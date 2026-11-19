"""Acceptance tests for BubbleSH mesh conversion and generated dataset."""
import json
import os
import pytest
from pathlib import Path
import numpy as np
from spherepar.bubblesh import icosphere_level3, real_sh_matrix, mesh_from_coefficients


def test_sh_roundtrip():
    directions,_=icosphere_level3(); Y=real_sh_matrix(directions,14)
    rng=np.random.default_rng(72); coeff=rng.normal(size=225); radii=Y@coeff
    fit=np.linalg.lstsq(Y,radii,rcond=None)[0]
    assert np.linalg.matrix_rank(Y)==225
    assert np.linalg.cond(Y)<10
    assert np.max(np.abs(fit-coeff))<1e-8


def test_vertex_order_stable():
    directions,faces=icosphere_level3(); coeff=np.zeros(225); coeff[0]=0.01
    other=coeff.copy(); other[2]=1e-5
    a,fa,_=mesh_from_coefficients(coeff,directions=directions,faces=faces)
    b,fb,_=mesh_from_coefficients(other,directions=directions,faces=faces)
    assert np.array_equal(fa,fb) and np.array_equal(directions,icosphere_level3()[0])
    assert np.allclose(a/np.linalg.norm(a,axis=1)[:,None],directions)
    assert np.allclose(b/np.linalg.norm(b,axis=1)[:,None],directions)


def test_generated_labels_paths_and_folds():
    root=Path(os.environ.get('BUBBLESH_DATA_ROOT','/media/olorin/mirko/data/deformated_blobs/bubblesh_l3/data'))
    labels=sorted((root/'labels').glob('bubble_*.json'))
    if not labels:
        pytest.skip(f'generated dataset not found under {root} (set BUBBLESH_DATA_ROOT)')
    configs={}
    excluded={row['sample_id'] for row in __import__('csv').DictReader((root/'exclude_list.csv').open())}
    for p in labels:
        d=json.loads(p.read_text()); configs[d['sample_id']]=d['metadata']['config']
        for key,rel in d['paths'].items():
            if key=='sphere' and not d['parametrization']['success']:
                assert d['sample_id'] in excluded
                continue
            assert (root/rel).is_file(), (p,rel)
    for fold in sorted((root/'folds').glob('fold*/bubble_forecast')):
        sets={s:(fold/f'{s}.txt').read_text().splitlines() for s in ('train','val','test')}
        confs={s:{configs[x] for x in ids if x in configs} for s,ids in sets.items()}
        assert not (confs['test'] & confs['train'])
        assert not (confs['test'] & confs['val'])
