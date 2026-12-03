from pathlib import Path
import hashlib, json, re, random
import numpy as np
import h5py
from PIL import Image
from scipy.ndimage import zoom, rotate
import torch
from torch.utils.data import Dataset
ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.joinpath('..','..','..','..').resolve()
DATA = SHARED / 'data'
PRETRAIN = SHARED / 'pretrained_pth'
# Reference EMCAD test_synapse.py:174. This is not the original BTCV 13-class map.
NAMES = ['background','aorta','gallbladder','left kidney','right kidney','liver','pancreas','spleen','stomach']
CASE = re.compile(r'(case\d+)_slice(\d+)$')
EXT = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_list(p):
    v = [x.strip() for x in Path(p).read_text().splitlines() if x.strip()]
    if not v or len(set(v)) != len(v): raise ValueError(f'Empty or duplicate list: {p}')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+',x) for x in v): raise ValueError(f'Invalid list entry: {p}')
    return v
def syn_paths(root):
    root=Path(root).resolve(); return root/'train_npz',root/'test_vol_h5',root/'lists/lists_Synapse'
def group(entries):
    d={}
    for x in entries:
        m=CASE.fullmatch(x)
        if not m: raise ValueError(f'Unexpected Synapse slice name: {x}')
        d.setdefault(m[1],[]).append((int(m[2]),x))
    for k,v in d.items():
        if len({i for i,_ in v})!=len(v):raise ValueError(f'Duplicate slice index: {k}')
        d[k]=[s for _,s in sorted(v)]
    return d
def make_split(root,out,nval,seed):
    tr,te,ls=syn_paths(root); train=read_list(ls/'train.txt'); test=read_list(ls/'test_vol.txt'); g=group(train)
    if set(g)&set(test): raise ValueError('Train/test patient overlap')
    if not 0<nval<len(g): raise ValueError('Invalid validation patient count')
    val=sorted(random.Random(seed).sample(sorted(g),nval)); train_ids=sorted(set(g)-set(val))
    obj={'dataset':'Synapse','source_train_sha256':sha(ls/'train.txt'),'source_test_sha256':sha(ls/'test_vol.txt'),'seed':seed,'train_cases':train_ids,'val_cases':val,'test_cases':test,'train_slices':[s for k in train_ids for s in g[k]],'val_slices':[s for k in val for s in g[k]]}
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f: json.dump(obj,f,indent=2)
    return obj
def load_split(root,path):
    tr,te,ls=syn_paths(root); obj=json.loads(Path(path).read_text()); g=group(read_list(ls/'train.txt')); test=read_list(ls/'test_vol.txt')
    if obj['source_train_sha256']!=sha(ls/'train.txt') or obj['source_test_sha256']!=sha(ls/'test_vol.txt'): raise ValueError('Source lists changed')
    a,b,c=(obj[k] for k in ('train_cases','val_cases','test_cases'))
    if any(not v or len(v)!=len(set(v)) for v in (a,b,c)) or set(a)&set(b) or (set(a)|set(b))&set(c) or set(a)|set(b)!=set(g) or c!=test: raise ValueError('Invalid patient split')
    for name,cases in [('train_slices',a),('val_slices',b)]:
        if sorted(obj[name])!=sorted(s for k in cases for s in g[k]): raise ValueError('Manifest slice mismatch')
    for s in obj['train_slices']+obj['val_slices']:
        if not (tr/(s+'.npz')).is_file(): raise FileNotFoundError(tr/(s+'.npz'))
    for k in c:
        if not (te/(k+'.npy.h5')).is_file(): raise FileNotFoundError(te/(k+'.npy.h5'))
    return obj

def checked(x,y,k):
    x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
    if not y.size or x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.equal(y,np.rint(y)).all() or y.min()<0 or y.max()>=k: raise ValueError(f'Invalid image/mask: {x.shape}, {y.shape}, classes={k}')
    return x,y.astype(np.uint8)
def npz_read(p):
    with np.load(p,allow_pickle=False) as z: x,y=checked(z['image'],z['label'],9)
    if x.ndim!=2 or x.min()<-1e-5 or x.max()>1.00001: raise ValueError(f'Expected normalized 2D CT: {p}')
    return x,y
def h5_read(p):
    with h5py.File(p,'r') as f: x,y=checked(f['image'][:],f['label'][:],9)
    if x.ndim!=3 or x.min()<-1e-5 or x.max()>1.00001: raise ValueError(f'Expected normalized 3D CT: {p}')
    return x,y

def resize(x,h,w,order):
    if x.shape[:2]==(h,w): return x
    z=zoom(x,(h/x.shape[0],w/x.shape[1])+((1,) if x.ndim==3 else ()),order=order)
    if z.shape[:2]!=(h,w): raise RuntimeError('Unexpected resize shape')
    return z

def prep(x,y,size,train=False):
    if train:
        if random.random() > .5:
            k=np.random.randint(0,4); x,y=np.rot90(x,k),np.rot90(y,k)
            axis=np.random.randint(0,2); x,y=np.flip(x,axis).copy(),np.flip(y,axis).copy()
        elif random.random() > .5:
            angle=np.random.randint(-20,20); x=rotate(x,angle,order=0,reshape=False); y=rotate(y,angle,order=0,reshape=False)
    x=resize(x,size,size,3 if x.ndim==2 else 1)
    x=x[None] if x.ndim==2 else x.transpose(2,0,1)
    x=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
    if y is None:return x
    y=resize(y,size,size,0)
    return x,torch.from_numpy(np.ascontiguousarray(y,dtype=np.int64))
class Training(Dataset):
    def __init__(self,kind,root,entries,size,augment): self.kind,self.root,self.entries,self.size,self.augment=kind,Path(root),entries,size,augment
    def __len__(self):return len(self.entries)
    def __getitem__(self,i):
        x,y=npz_read(self.root/(self.entries[i]+'.npz')); return prep(x,y,self.size,self.augment)

def val_volumes(root,manifest,volume_dir):
    # Requires complete patient volumes, never uses test_vol for validation.
    for case in manifest['val_cases']:
        p=Path(volume_dir)/(case+'.npy.h5')
        if not p.is_file(): raise FileNotFoundError(f'Independent full validation volume required: {p}')
        x,y=h5_read(p)
        # Verify against all listed training slices (not just name), reject reordered or altered volumes.
        for s in group(manifest['val_slices'])[case]:
            i=int(CASE.fullmatch(s)[2]); xi,yi=npz_read(Path(root)/'train_npz'/(s+'.npz'))
            if i>=len(x) or not np.allclose(x[i],xi,atol=1e-6,rtol=1e-5) or not np.array_equal(y[i],yi): raise ValueError(f'Validation volume/slice mismatch: {case}/{s}')
        yield case,x,y

def val_from_slices(root,manifest,raw_img_dir,listed_only=False):
    # Verify full slice coverage against the original image depth, not an assumed depth.
    if not listed_only:
        import nibabel as nib
    g=group(manifest['val_slices'])
    for case in manifest['val_cases']:
        ids=[int(CASE.fullmatch(s)[2]) for s in g[case]]
        if ids!=list(range(len(ids))):
            raise ValueError(f'Noncontiguous or nonzero-start validation slices: {case}')
        raw_shape=None
        if not listed_only:
            base=Path(raw_img_dir)/case.replace('case','img',1)
            p=next((q for q in (Path(str(base)+'.nii.gz'),Path(str(base)+'.nii')) if q.is_file()),None)
            if p is None:raise FileNotFoundError(f'Raw CT missing: {base}.nii[.gz]; provide VAL_VOLUME_DIR or explicitly use VAL_MODE=listed_slices')
            raw_shape=nib.load(str(p)).shape
            if len(raw_shape)!=3 or len(ids)!=raw_shape[2]:raise ValueError(f'Incomplete validation slices: {case}; provide independent full H5 volumes')
        xy=[npz_read(Path(root)/'train_npz'/(s+'.npz')) for s in g[case]]
        x,y=(np.stack(t) for t in zip(*xy))
        if raw_shape is not None and x.shape!=(raw_shape[2],raw_shape[0],raw_shape[1]):raise ValueError(f'Raw/processed shape mismatch: {case}')
        yield case,x,y

ACDC_NAMES=['background','RV','MYO','LV']
ACDC_SLICE=re.compile(r'(case_?\d+)_slice(ED|ES)_(\d+)',re.I)
ACDC_VOL=re.compile(r'(case_?\d+)_volume_(ED|ES)',re.I)
def acdc_state(root):
    root=Path(root); result={}; pats={}; sources={}
    for phase in ('train','valid','test'):
        path=root/'lists_ACDC'/f'{phase}.txt'; names=[x.strip() for x in path.read_text().splitlines() if x.strip()]
        sources[phase]=sha(path); rows=[]; unique=set(); pats[phase]=set()
        for name in names:
            stem=Path(name).stem if name.endswith('.npz') else name
            m=(ACDC_VOL if phase=='test' else ACDC_SLICE).fullmatch(stem)
            if not m or stem.lower() in unique:raise ValueError(f'Invalid/duplicate ACDC name: {name}')
            unique.add(stem.lower()); pats[phase].add(int(re.search(r'\d+',m[1])[0]))
            p=root/phase/(stem+'.npz')
            if not p.is_file():raise FileNotFoundError(p)
            case="case_%03d_volume_%s" % (int(re.search(r"\d+",m[1])[0]),m[2].upper())
            rows.append((case,int(m[3]) if phase!='test' else None,str(p)))
        if not rows:raise ValueError(f'Empty {phase}')
        result[phase]=rows
    if pats['train']&pats['valid'] or pats['train']&pats['test'] or pats['valid']&pats['test']:raise ValueError('ACDC patient overlap')
    return result, sources

def acdc_read(p,ndim):
    with np.load(p,allow_pickle=False) as z:x,y=checked(z['img'],z['label'],4)
    if x.ndim!=ndim or x.shape!=y.shape:raise ValueError(f'ACDC unexpected shape: {p}')
    return x,y

def acdc_cases(s,phase):
    if phase=='test':
        for case,_,p in s['test']:yield case,*acdc_read(p,3)
    else:
        g={}
        for case,i,p in s['valid']:g.setdefault(case,[]).append((i,p))
        for case,items in sorted(g.items()):
            items.sort(); ids=[i for i,_ in items]
            if ids!=list(range(ids[0],ids[-1]+1)) or ids[0] not in (0,1):raise ValueError(f'Noncontiguous ACDC volume: {case}')
            xy=[acdc_read(p,2) for _,p in items];yield case,*(np.stack(z) for z in zip(*xy))

class ACDCTraining(Dataset):
    def __init__(self,rows,size):self.rows,self.size=rows,size
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return prep(*acdc_read(self.rows[i][2],2),self.size,True)
