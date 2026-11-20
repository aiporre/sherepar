#!/usr/bin/env python3
"""Build the fixed-correspondence BubbleSH forecasting dataset."""
from __future__ import annotations
import argparse, csv, json, os, sys, time, traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from spherepar.bubblesh import HORIZONS_MS, icosphere_level3, real_sh_matrix
from spherepar.spherical_parametrization import compute_spherical_parametrization

DEFAULT_MANIFEST=Path.home()/'Documents/temp/bubblesh/bubblesh_manifest.json'
DEFAULT_OUT=Path('/media/olorin/mirko/data/deformated_blobs/bubblesh_l3/data')

def _cmcf_job(task):
    sid, vertices, faces, repository, binary, degree, threads = task
    started=time.perf_counter()
    try:
        sphere, meta=compute_spherical_parametrization(vertices,faces,method='spheremap',
            spheremap_repository=repository,spheremap_binary=binary,spheremap_iters=25,
            spheremap_step_size=1.0,spheremap_threads=threads,spheremap_no_center=False,
            spheremap_degree=degree,spheremap_a_steps=10,spheremap_a_step_size=0.05,
            spheremap_poincare_max_norm=2.0,spheremap_c2i=0,spheremap_gss_tolerance=1e-6)
        return sid, np.asarray(sphere), meta, time.perf_counter()-started, None
    except Exception as e:
        return sid, None, {}, time.perf_counter()-started, f'{type(e).__name__}: {e}'

def _write_mesh(path, vertices, faces):
    trimesh.Trimesh(vertices=np.asarray(vertices),faces=np.asarray(faces),process=False).export(path)

def _distortion(vertices, sphere, faces):
    m=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    s=trimesh.Trimesh(vertices=sphere,faces=faces,process=False)
    a=np.asarray(m.area_faces); b=np.asarray(s.area_faces)
    ratio=b/np.maximum(a,1e-30)
    return {'sphere_face_area_min':float(b.min()),'sphere_face_area_max':float(b.max()),'sphere_face_area_mean':float(b.mean()),
      'face_area_ratio_min':float(ratio.min()),'face_area_ratio_max':float(ratio.max()),'face_area_ratio_mean':float(ratio.mean()),
      'face_area_ratio_std':float(ratio.std()),'inverted_or_degenerate_faces':int(np.count_nonzero(b<=1e-14))}

def _sphere_fold_error(sphere, faces):
    """Same criterion as pmconv's ADNI/BubbleSH reader (validate_sphere)."""
    sv=np.asarray(sphere,dtype=float); sv=sv/np.linalg.norm(sv,axis=1)[:,None]; tri=sv[np.asarray(faces)]
    det=np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2]))
    if np.all(det>1e-12) or np.all(det<-1e-12): return None
    return 'folded or degenerate sphere faces'

def build(args):
    t0=time.perf_counter(); mp=Path(args.manifest).expanduser().resolve(); manifest=json.loads(mp.read_text()); out=Path(args.output_root).expanduser().resolve()
    for d in ('meshes','signals','spheres','labels','folds','logs'): (out/d).mkdir(parents=True,exist_ok=True)
    template,faces=icosphere_level3(); Y=real_sh_matrix(template,manifest['l_max']); configs=manifest['configurations']
    train_stride=args.train_stride or manifest.get('training_stride_ms') or 20; test_stride=manifest['test_stride_ms']
    raw_dir=Path(args.raw_dir).expanduser().resolve() if args.raw_dir else Path('/home/olorin/Documents/Phd/data/bubblesh/extracted/raw')
    rows=[]; sample_config={}; counts=Counter(); timings=[]; errors=[]; excluded=[]; pending=[]
    for config,info in configs.items():
        z=np.load(mp.parent/info['cache']); coeff=z['coefficients']; valid=z['validity']; segids=z['segment_ids']; times=z['time_ms']; R=info['diameter_mm']*0.0005
        stride=train_stride
        starts=np.r_[0,np.flatnonzero(np.diff(segids))+1]; ends=np.r_[starts[1:],len(segids)]
        segmeta={int(seg['segment_id']):int(seg['bubble']) for seg in info['segments']}
        for a,b in zip(starts,ends):
            for end in range(a+19,b,stride):
                if not np.all(valid[end-19:end+1]): continue
                tm=int(times[end]); bubble_number=segmeta[int(segids[end])]; sid=f'bubble_{config}_b{bubble_number:02d}_t{tm:06d}'
                future=[]; mask=[]
                for h in HORIZONS_MS:
                    ix=end+h; ok=ix<b and bool(valid[ix]); mask.append(ok); future.append(coeff[ix] if ok else coeff[end])
                hist=(coeff[end-19:end+1]@Y.T/R).T.astype(np.float32)
                last=coeff[end]@Y.T
                target=((np.stack(future)@Y.T-last[None,:])/R).T.astype(np.float32)
                target_mask=np.asarray(mask,dtype=bool)
                vertices=(last/R)[:,None]*template
                row={'sample_id':sid,'config':config,'time_ms':tm,'R':R,'diameter_mm':info['diameter_mm'],'eps':info['gas_fraction_percent'],'bubble':segmeta[int(z['segment_ids'][end])],'test_eligible':((end-a-19)%test_stride==0),'history':hist,'target':target,'mask':target_mask,'vertices':vertices}
                rows.append(row); sample_config[sid]=config
    rows.sort(key=lambda r:(r['config'],r['time_ms'],r['sample_id']))
    if args.subsample:
        # stratified random subset: each configuration keeps a share proportional to its size (fixed seed)
        rng=np.random.default_rng(args.subsample_seed); by_cfg={}
        for r in rows: by_cfg.setdefault(r['config'],[]).append(r)
        total=len(rows); keep=[]
        for cfg in sorted(by_cfg):
            group=by_cfg[cfg]; n=min(len(group),max(1,round(args.subsample*len(group)/total)))
            idx=np.sort(rng.choice(len(group),size=n,replace=False)); keep.extend(group[i] for i in idx)
        rows=sorted(keep,key=lambda r:(r['config'],r['time_ms'],r['sample_id']))
    if args.limit: rows=rows[:args.limit]
    print(f'Preparing {len(rows)} samples (stride train={train_stride} ms, test={test_stride} ms)',flush=True)
    pending_tasks=[]
    rows_by_id={r['sample_id']:r for r in rows}
    for r in rows:
        sid=r['sample_id']; signal=out/'signals'/f'{sid}.npy'; target=out/'signals'/f'{sid}_target.npy'; mask=out/'signals'/f'{sid}_target_mask.npy'; label=out/'labels'/f'{sid}.json'; mesh=out/'meshes'/f'{sid}.obj'; sphere=out/'spheres'/f'{sid}.obj'
        if all(p.exists() for p in (signal,target,mask,label,mesh,sphere)):
            try:
                meta=json.loads(label.read_text())['parametrization']
                fold_err=_sphere_fold_error(trimesh.load(sphere,process=False).vertices,faces) if meta.get('success') else None
                if meta.get('success') and fold_err is None: counts[(r['config'],'success')]+=1
                else: excluded.append((sid,fold_err or meta.get('error','previous CMCF failure')))
                continue
            except Exception: pass
        _write_mesh(mesh,r['vertices'],faces); np.save(signal,r['history']); np.save(target,r['target']); np.save(mask,r['mask'])
        pending_tasks.append((sid,r['vertices'],faces,args.spheremap_repository,args.spheremap_binary,args.spheremap_degree,args.spheremap_threads))
    poolsize=max(1,args.workers)
    with ProcessPoolExecutor(max_workers=poolsize) as pool:
      chunk_size=max(poolsize*8,32)
      for chunk_start in range(0,len(pending_tasks),chunk_size):
        chunk=pending_tasks[chunk_start:chunk_start+chunk_size]
        futs={pool.submit(_cmcf_job,t):t for t in chunk}
        for f in as_completed(futs):
            sid,sphere,meta,elapsed,error=f.result(); timings.append(elapsed); r=rows_by_id[sid]
            n=len(timings)
            sphere_path=out/'spheres'/f'{sid}.obj'; success=sphere is not None
            if success and error is None:
                error=_sphere_fold_error(sphere,faces)
                if error is not None:
                    # keep the OBJ for inspection, exclude the sample from training
                    _write_mesh(sphere_path,sphere,faces); success=False
            if success:
                _write_mesh(sphere_path,sphere,faces); distortion=_distortion(r['vertices'],sphere,faces); counts[(r['config'],'success')]+=1
            else:
                distortion={}; excluded.append((sid,error)); errors.append({'sample_id':sid,'error':error})
            label={'schema_version':'0.2','sample_id':sid,'name':sid,'metadata':{'dataset_name':'bubblesh','config':r['config'],'diameter_mm':r['diameter_mm'],'gas_fraction_eps':r['eps']/100.0,'file':next((x.name for x in raw_dir.glob(r['config']+'*.parquet')),r['config']+'.parquet'),'sim':r['config'],'bub_num':r['bubble'],'time_ms':r['time_ms'],'R':r['R'],'R_m':r['R'],'dt_ms':1,'normalization':'nominal radius R'},'paths':{'mesh':f'meshes/{sid}.obj','signal':f'signals/{sid}.npy','label':f'labels/{sid}.json','sphere':f'spheres/{sid}.obj','target':f'signals/{sid}_target.npy','target_mask':f'signals/{sid}_target_mask.npy'},'mesh':{'n_vertices':642,'n_faces':1280,'topology_id':'icosphere_l3','coordinate_system':'xyz','units':'m','distance_stats':{'radius_min_m':float(np.linalg.norm(r['vertices'],axis=1).min()),'radius_max_m':float(np.linalg.norm(r['vertices'],axis=1).max())}},'parametrization':{'method':'spheremap_cmcf','success':success,'error':error,'distortion':distortion,'backend_diagnostics':meta},'signals':{'history':{'dtype':'float32','shape':[642,20],'normalization':'r/R','time_order':'oldest_to_newest','time_ms':[r['time_ms']-19,r['time_ms']]},'target':{'dtype':'float32','shape':[642,6],'quantity':'(r_{t+h}-r_t)/R','horizons_ms':list(HORIZONS_MS)},'target_mask':{'dtype':'bool','shape':[6],'horizons_ms':list(HORIZONS_MS)}},'tasks':{'bubble_forecast':{'valid':True,'label':f'signals/{sid}_target.npy','horizons_ms':list(HORIZONS_MS),'mask':f'signals/{sid}_target_mask.npy','normalization':'radial increments divided by nominal radius R'}}}
            (out/'labels'/f'{sid}.json').write_text(json.dumps(label,indent=2)+'\n')
            if not success: (out/'spheres'/f'{sid}.failed').write_text(error+'\n')
            if n%100==0:
                progress={'cmcf_completed_this_run':n,'cmcf_total_this_run':len(pending_tasks),'cmcf_success':n-len(errors),'cmcf_failures':len(errors),'elapsed_seconds':time.perf_counter()-t0}
                (out/'logs/progress.json').write_text(json.dumps(progress,indent=2)+'\n')
                print(f'CMCF {n}/{len(pending_tasks)} complete',flush=True)
    # Fold files include only successful sphere maps.
    success_ids=[]
    for r in rows:
        p=out/'labels'/f"{r['sample_id']}.json"
        if p.exists() and json.loads(p.read_text()).get('parametrization',{}).get('success'): success_ids.append(r['sample_id'])
    for fold_name,f in manifest['folds'].items():
        fold=out/'folds'/f'fold{fold_name[-1]}'/'bubble_forecast'; fold.mkdir(parents=True,exist_ok=True)
        for split in ('train','val','test'):
            ids=[sid for sid in success_ids if sample_config.get(sid, sid.split('_t')[0].removeprefix('bubble_')) in f[f'{split}_ids'] and (split!='test' or rows_by_id[sid]['test_eligible'])]
            (fold/f'{split}.txt').write_text(''.join(s+'\n' for s in sorted(ids)))
        assert not (set(f['test_ids']) & (set(f['train_ids'])|set(f['val_ids'])))
    with (out/'exclude_list.csv').open('w',newline='') as fh:
        w=csv.writer(fh); w.writerow(['sample_id','reason']); w.writerows(sorted(excluded))
    (out/'logs/errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    summary={'manifest':str(mp),'manifest_sha256':manifest.get('manifest_sha256'),'sample_count':len(rows),'train_stride_ms':train_stride,'test_stride_ms':test_stride,'cmcf_completed_this_run':len(timings),'cmcf_success':sum(1 for r in rows if (out/'labels'/f"{r['sample_id']}.json").exists() and json.loads((out/'labels'/f"{r['sample_id']}.json").read_text()).get('parametrization',{}).get('success')),'cmcf_failures':len(excluded),'cmcf_failure_rate':len(excluded)/max(len(rows),1),'cmcf_seconds_total':sum(timings),'wall_seconds':time.perf_counter()-t0,'counts_per_config_split':{}}
    for fold_name,f in manifest['folds'].items():
        summary['counts_per_config_split'][fold_name]={s:dict(Counter(sample_config.get(sid,'unknown') for sid in (out/'folds'/f'fold{fold_name[-1]}'/'bubble_forecast'/f'{s}.txt').read_text().splitlines())) for s in ('train','val','test')}
    (out/'logs/generation_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',default=str(DEFAULT_MANIFEST)); p.add_argument('--raw-dir',default=None); p.add_argument('--output-root',default=str(DEFAULT_OUT)); p.add_argument('--limit',type=int); p.add_argument('--subsample',type=int,help='stratified random subset of N samples over all configurations (keeps every fold populated)'); p.add_argument('--subsample-seed',type=int,default=0); p.add_argument('--workers',type=int,default=max(1,min(8,os.cpu_count() or 1))); p.add_argument('--train-stride',type=int); p.add_argument('--spheremap-repository',default='/home/olorin/Documents/Phd/code/MoebiusRegistration'); p.add_argument('--spheremap-binary',default=None); p.add_argument('--spheremap-degree',type=int,default=1,help='SphereMap degree; 1 = FAUST/ADNI V6-V7 setting'); p.add_argument('--spheremap-threads',type=int,default=1,help='threads per SphereMap call (workers x threads <= cores)'); args=p.parse_args(); build(args)
if __name__=='__main__': main()
