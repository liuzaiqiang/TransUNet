"""Read-only inspection of real data and optional raw-to-processed Synapse label audit."""
import argparse, hashlib, json, logging
from pathlib import Path
from collections import defaultdict
from .paths import SYNAPSE_SPLIT
import numpy as np
from .data import DATA, NAMES, load_split, syn_paths, group, npz_read, h5_read, val_volumes, val_from_slices, sha

# BTCV original 13-organ label space; never apply this table to existing 0..8 masks.
BTCV_TO_EXPECTED = {0:0, 1:7, 2:4, 3:3, 4:2, 5:0, 6:5, 7:8, 8:1, 9:0, 10:0, 11:6, 12:0, 13:0}

def raw_audit(root,split,raw_root):
    import nibabel as nib
    cross=np.zeros((14,9),dtype=np.int64); missing=[]; mismatch=[]; seen=0
    raw=Path(raw_root)
    for phase, ids in [('TrainSet',split['train_cases']+split['val_cases']),('TestSet',split['test_cases'])]:
        g=group(split['train_slices']+split['val_slices']) if phase=='TrainSet' else None
        for case in ids:
            name=case.replace('case','label',1); candidates=[raw/phase/'label'/(name+ext) for ext in ('.nii.gz','.nii')]
            p=next((p for p in candidates if p.is_file()),None)
            if p is None:missing.append(case);continue
            z=np.asanyarray(nib.load(str(p)).dataobj)
            if z.ndim!=3 or not np.isfinite(z).all() or not np.equal(z,np.rint(z)).all() or z.min()<0 or z.max()>13: raise ValueError(f'Not BTCV raw label space: {p}')
            z=z.transpose(2,0,1).astype(np.uint8);lut=np.array([BTCV_TO_EXPECTED[i] for i in range(14)],np.uint8)
            if g is None:
                _,target=h5_read(Path(root)/'test_vol_h5'/(case+'.npy.h5')); pairs=[(z,target)]
            else:
                pairs=[]
                for s in g[case]:
                    idx=int(s.rsplit('_slice',1)[1]);_,target=npz_read(Path(root)/'train_npz'/(s+'.npz'))
                    if idx>=len(z):raise ValueError(f'Raw slice index outside volume: {s}')
                    pairs.append((z[idx],target))
            bad=0
            for a,b in pairs:
                if a.shape!=b.shape:raise ValueError(f'Raw/processed label shape mismatch: {case}')
                cross+=np.bincount(a.ravel().astype(np.int64)*9+b.ravel(),minlength=126).reshape(14,9)
                bad+=int(np.count_nonzero(lut[a]!=b))
            if bad:mismatch.append({'case':case,'mismatched_voxels':bad})
            seen+=1
    absent=[i for i in BTCV_TO_EXPECTED if BTCV_TO_EXPECTED[i]!=0 and cross[i].sum()==0]
    return {'raw_to_processed_expected':BTCV_TO_EXPECTED,'processed_names':NAMES,'cross_tab_raw_rows_processed_columns':cross.tolist(),'cases_checked':seen,'missing_raw_cases':missing,'mismatch':mismatch,'raw_foreground_ids_without_evidence':absent,'status':'PASS' if seen and not missing and not mismatch and not absent else 'BLOCKED_OR_MISMATCH','note':'Only valid for documented original BTCV label IDs and the same raw/processed voxel orientation. No mask modification.'}

def main():
    from .data import acdc_state, acdc_read, acdc_cases
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['Synapse','ACDC']);p.add_argument('--data-root');p.add_argument('--split');p.add_argument('--val-volume-dir');p.add_argument('--val-mode',choices=['verified_volume','listed_slices'],default='verified_volume');p.add_argument('--raw-img-dir');p.add_argument('--audit-raw-labels',action='store_true');p.add_argument('--raw-root');p.add_argument('--out',required=True);a=p.parse_args()
    root=Path(a.data_root or DATA/a.dataset).resolve();r={'dataset':a.dataset,'root':str(root),'status':'PASS','partitions':{},'warnings':[]}
    if a.dataset=='Synapse':
        if not a.split:a.split=str(SYNAPSE_SPLIT)
        if not Path(a.split).is_file():raise FileNotFoundError(f'Shared split missing: {a.split}')
        if a.val_volume_dir and a.val_mode=='listed_slices':raise ValueError('Conflicting validation modes')
        r['validation_scope']=a.val_mode
        if a.val_mode=='listed_slices':r['warnings'].append('Patient-held-out listed slices only; complete depth not independently established; validation surface distances disabled')
        s=load_split(root,a.split);r['split_sha256']=sha(a.split);k=9
        its={'train':((id,*npz_read(root/'train_npz'/(id+'.npz'))) for id in s['train_slices']),'val':val_volumes(root,s,a.val_volume_dir) if a.val_volume_dir else val_from_slices(root,s,a.raw_img_dir or root/'Abdomen/RawData/TrainSet/img',listed_only=a.val_mode=='listed_slices'),'test':((id,*h5_read(root/'test_vol_h5'/(id+'.npy.h5'))) for id in s['test_cases'])}
        if a.audit_raw_labels:r['label_audit']=raw_audit(root,s,a.raw_root or root/'Abdomen/RawData');r['status']=r['label_audit']['status']
        else:r['warnings'].append('Semantic mapping not independently established')
    else:
        s,h=acdc_state(root);k=4;r['list_hashes']=h;its={'train':((case,*acdc_read(path,2)) for case,_,path in s['train']),'val':acdc_cases(s,'val'),'test':acdc_cases(s,'test')};r['warnings'].append('ACDC semantic mapping and completeness of phase volumes need external provenance')
    for phase,it in its.items():
        count=0;hist=np.zeros(k,dtype=np.int64)
        for name,x,y in it:count+=1;hist+=np.bincount(y.ravel(),minlength=k)
        if not count:raise ValueError('Empty '+phase)
        r['partitions'][phase]={'count':count,'class_voxels':hist.tolist()}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['status']=='PASS' else 2)
if __name__=='__main__':main()
