"""BubbleSH SH evaluation and level-3 mesh helpers."""
from __future__ import annotations
import numpy as np
import trimesh
from scipy.special import sph_harm_y

HORIZONS_MS = (1, 2, 5, 10, 20, 40)

def icosphere_level3():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    return mesh.vertices.astype(np.float64), mesh.faces.astype(np.int64)

def real_sh_matrix(directions: np.ndarray, l_max: int = 14) -> np.ndarray:
    u=np.asarray(directions,dtype=np.float64)
    theta=np.arccos(np.clip(u[:,2],-1,1)); phi=np.arctan2(u[:,1],u[:,0]); cols=[]
    for l in range(l_max+1):
        for m in range(-l,l+1):
            y=sph_harm_y(l,abs(m),theta,phi)
            if m>0: cols.append(np.sqrt(2)*(-1)**m*y.real)
            elif m<0: cols.append(np.sqrt(2)*(-1)**m*y.imag)
            else: cols.append(y.real)
    return np.stack(cols,axis=1)

def radii_from_coefficients(coefficients: np.ndarray, directions: np.ndarray, l_max: int = 14) -> np.ndarray:
    c=np.asarray(coefficients)
    if c.shape[-1] != (l_max+1)**2: raise ValueError(f"expected {(l_max+1)**2} coefficients")
    return c @ real_sh_matrix(directions,l_max).T

def mesh_from_coefficients(coefficients: np.ndarray, *, directions=None, faces=None, l_max=14):
    template, template_faces=icosphere_level3()
    directions=template if directions is None else np.asarray(directions)
    faces=template_faces if faces is None else np.asarray(faces)
    radii=radii_from_coefficients(coefficients,directions,l_max)
    if np.any(~np.isfinite(radii)) or np.any(radii<=0): raise ValueError("sampled radii must be finite and positive")
    return radii[:,None]*directions,faces.copy(),radii
