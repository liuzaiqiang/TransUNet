import argparse,csv,json,logging,os,random,subprocess,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import ROOT,DATA,PRETRAIN,NAMES,ACDC_NAMES,make_split,load_split,sha,Training,val_volumes,val_from_slices,h5_read,prep,resize,acdc_state,acdc_cases,ACDCTraining
from .model import build,load_pretrained,sha_file,loss_parts
from .paths import SYNAPSE_SPLIT, DEFAULT_PRETRAIN
from .experiment_paths import training_spec, training_path, test_path, training_log_name
from .metrics import metric,summary
from .visualize import save_masks, check_overlay, render_directory
from contextlib import nullcontext

def dump(p,o):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(tmp,p)
def atomic_save(o,p):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(o,tmp);os.replace(tmp,p)
def gitsha():
    try:return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:return 'UNAVAILABLE'
def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def worker_seed(i):
    s=torch.initial_seed()%2**32;random.seed(s);np.random.seed(s)
def sync(d):
    if d.type=='cuda':torch.cuda.synchronize(d)
def log_setup(out,phase,c):
    if phase=='train':
        path=ROOT/'logs';path.mkdir(parents=True,exist_ok=True);f=path/training_log_name(c,out.name)
    else:
        f=out/f'{phase}.log'
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(f,encoding='utf8')],force=True)
    return str(f.resolve())
def state(c):
    root=Path(c['data_root'])
    if c['dataset']=='Synapse':return load_split(root,c['split']),sha(c['split'])
    s,hashes=acdc_state(root);return s,hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
def cases(c,s,phase):
    root=Path(c['data_root'])
    if c['dataset']=='ACDC':yield from acdc_cases(s,phase);return
    if phase=='val':
        yield from (val_volumes(root,s,c['val_volume_dir']) if c['val_volume_dir'] else val_from_slices(root,s,c['raw_img_dir'],listed_only=c.get('val_mode')=='listed_slices'))
    else:
        for name in s['test_cases']:yield name,*h5_read(root/'test_vol_h5'/(name+'.npy.h5'))
@torch.inference_mode()
def predict(m,x,c,d):
    m.eval();out=[];fw=0.;start=time.perf_counter()
    for sl in x:
        t=prep(sl,None,c['size'])[None].to(d);sync(d);t0=time.perf_counter();z=m(t);sync(d);fw+=time.perf_counter()-t0
        if z.shape!=(1,c['classes'],c['size'],c['size']) or not torch.isfinite(z).all():raise RuntimeError('Invalid output logits')
        out.append(resize(z.argmax(1)[0].cpu().numpy().astype(np.uint8),*sl.shape,0))
    return np.stack(out),fw,time.perf_counter()-start

def evaluate(m,c,s,d,phase,out=None,limit=0,overlay=False,surface=True,png_stride=1,max_png_slices=0):
    from itertools import islice
    if phase=='val' and c.get('val_mode')=='listed_slices':surface=False
    rows=[];times=[];start=time.perf_counter();names=NAMES if c['dataset']=='Synapse' else ACDC_NAMES
    for name,x,y in islice(cases(c,s,phase),limit or None):
        t=time.perf_counter();p,fw,pr=predict(m,x,c,d);cr=[]
        for k in range(1,c['classes']):
            r=metric(p==k,y==k,surface=surface);r.update(case=name,class_id=k,organ=names[k]);rows.append(r);cr.append(r)
        met=time.perf_counter()-t-pr
        if out:save_masks(Path(out)/'predictions',name,x,y,p,c['dataset'],False)
        times.append(dict(case=name,forward_s=fw,prediction_s=pr,metrics_s=met,total_s=time.perf_counter()-t,slices=len(x)))
        logging.info('%s %s %s',phase,name,summary(cr))
    if not rows:raise RuntimeError('No evaluated cases')
    r=summary(rows);r.update(phase=phase,distance_unit='voxel_grid',elapsed_s=time.perf_counter()-start,forward_s=sum(t['forward_s'] for t in times),prediction_s=sum(t['prediction_s'] for t in times),slices=sum(t['slices'] for t in times));r['forward_fps']=r['slices']/r['forward_s'] if r['forward_s'] else None
    r['by_organ']={k:summary([v for v in rows if v['organ']==k]) for k in names[1:]};r['by_case']={k:summary([v for v in rows if v['case']==k]) for k in sorted({v['case'] for v in rows})}
    r['validation_scope']=c.get('val_mode','verified_volume') if phase=='val' else None
    r['assd_definition']='mean of two directed surface-distance means'
    if out:
        for filename,rr in [('metrics.csv',rows),('timing.csv',times)]:
            with (Path(out)/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
        dump(Path(out)/'summary.json',r)
        if overlay:render_directory(Path(out)/'predictions',c['dataset'],png_stride,max_png_slices)
    return r

def train(a):
    lr,budget_kind,budget_value=training_spec(a)
    d=torch.device(a.device);seed_all(a.seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if d.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: activate the working GPU PyTorch environment and check CUDA_VISIBLE_DEVICES')
    if a.amp and d.type!='cuda':raise ValueError('AMP requires CUDA')
    if not a.smoke and (a.random_init or a.max_batches):raise ValueError('Random initialization / truncated batches only in smoke')
    if a.smoke and a.max_batches<1:raise ValueError('Smoke needs positive --max-batches')
    if not a.smoke and not a.label_map_source:raise ValueError('Document semantic label evidence --label-map-source')
    if a.dataset=='Synapse' and not a.split:a.split=str(SYNAPSE_SPLIT)
    if a.dataset=='Synapse' and not Path(a.split).is_file():raise FileNotFoundError(f'Shared split missing: {a.split}; reuse an existing manifest or create one explicitly via prepare-synapse')
    val_mode=getattr(a,'val_mode','verified_volume')
    if a.val_volume_dir and val_mode=='listed_slices':raise ValueError('Choose either VAL_VOLUME_DIR or VAL_MODE=listed_slices, not both')
    root=Path(a.data_root or DATA/a.dataset).resolve();pre=Path(a.pretrained or DEFAULT_PRETRAIN).resolve()
    if not a.random_init and not pre.is_file():raise FileNotFoundError(f'Official pretrained weights required: {pre}')
    c=dict(dataset=a.dataset,data_root=str(root),split=str(Path(a.split).resolve()) if a.split else None,val_volume_dir=str(Path(a.val_volume_dir).resolve()) if a.val_volume_dir else None,raw_img_dir=str(Path(a.raw_img_dir or root/'Abdomen/RawData/TrainSet/img').resolve()),label_map_source=a.label_map_source,size=a.size,classes=9 if a.dataset=='Synapse' else 4,model='R50-ViT-B_16',n_skip=3,patch=16,seed=a.seed,batch=a.batch,lr=lr,workers=a.workers,amp=a.amp,smoke=a.smoke,topn=a.topn,git=gitsha(),torch=str(torch.__version__),optimizer='SGD',momentum=.9,weight_decay=.0001,loss='0.5 CE + 0.5 original squared Dice including background',scheduler='original polynomial power 0.9 after optimizer update',selection='validation Dice only; earliest epoch wins ties',device=str(d),pretrained=str(pre) if not a.random_init else None)
    if min(a.batch,a.topn,a.size)<1 or a.workers<0 or c['lr']<=0:raise ValueError('Invalid arguments')
    s,fp=state(c);c['split_sha256']=fp;c['val_mode']=val_mode if a.dataset=='Synapse' else 'acdc_listed_volumes'
    tr=Training('Synapse',root/'train_npz',s['train_slices'],a.size,True) if a.dataset=='Synapse' else ACDCTraining(s['train'],a.size)
    loader=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=d.type=='cuda',worker_init_fn=worker_seed,generator=torch.Generator().manual_seed(a.seed))
    steps=len(loader);budget=budget_value*steps if budget_kind=='epochs' else budget_value
    if budget<1:raise ValueError('Invalid budget')
    c['max_iterations']=budget;c['epoch_budget']=a.epochs;c['steps_per_epoch']=steps;c['budget_kind']=budget_kind;c['budget_value']=budget_value
    # Verify validation exists without opening test contents.
    for name,x,y in cases(c,s,'val'):
        logging.info('Prechecked validation case %s shape=%s',name,x.shape)
        del x,y
    out=Path(a.out).expanduser().resolve() if a.out else training_path(a,ROOT)
    out.mkdir(parents=True,exist_ok=False);c['run_dir']=str(out);c['run_id']=out.name;c['log_file']=log_setup(out,'train',c);dump(out/'config.json',c)
    print('RUN_DIR='+str(out),flush=True)
    m=build(c);pr=load_pretrained(m,pre) if not a.random_init else {'status':'RANDOM_INIT_SMOKE_ONLY'};dump(out/'pretrain_audit.json',pr);m=m.to(d)
    logging.info('config=%s params=%s',c,sum(p.numel() for p in m.parameters()));dump(out/'complexity.json',dict(params=sum(p.numel() for p in m.parameters()),trainable_params=sum(p.numel() for p in m.parameters() if p.requires_grad),macs=None,reason='Run medical.profile separately'))
    opt=torch.optim.SGD(m.parameters(),lr=c['lr'],momentum=.9,weight_decay=.0001);scaler=(torch.amp.GradScaler('cuda',enabled=True) if hasattr(torch,'amp') and hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler(enabled=True)) if a.amp else None
    it=0;epoch=0;ranked=[];hist=[]
    while it<budget:
        epoch+=1;m.train();t=time.perf_counter();sums=np.zeros(3);n=0
        if d.type=='cuda':torch.cuda.reset_peak_memory_stats(d)
        for x,y in loader:
            if it>=budget:break
            x,y=x.to(d),y.to(d);opt.zero_grad(set_to_none=True)
            with (torch.autocast(device_type=d.type,enabled=True) if a.amp else nullcontext()):z=m(x);loss,ce,di=loss_parts(z,y,c['classes'])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            if scaler is None:loss.backward()
            else:scaler.scale(loss).backward();scaler.unscale_(opt)
            grads=[torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None]
            if not grads or not torch.stack(grads).all().item():raise RuntimeError('Missing or nonfinite gradients')
            if scaler is None:opt.step()
            else:scaler.step(opt);scaler.update()
            sums+=np.array([float(v.detach()) for v in (loss,ce,di)])*len(x);n+=len(x)
            # Author sets next-step LR after update, using zero-based iteration.
            for g in opt.param_groups:g['lr']=c['lr']*(1-it/budget)**.9
            it+=1;logging.info('epoch=%d iter=%d/%d loss=%.6f ce=%.6f dice_loss=%.6f lr=%.8g',epoch,it,budget,float(loss.detach()),float(ce.detach()),float(di.detach()),opt.param_groups[0]['lr'])
        if not n:raise RuntimeError('No training samples')
        v=evaluate(m,c,s,d,'val',limit=1 if a.smoke else 0,surface=False);score=v['dice']
        if score is None:raise RuntimeError('Undefined validation Dice')
        row=dict(epoch=epoch,iteration=it,train_samples=n,loss=float(sums[0]/n),ce=float(sums[1]/n),dice_loss=float(sums[2]/n),val_dice=score,val_iou=v['iou'],elapsed_s=time.perf_counter()-t,peak_allocated_bytes=torch.cuda.max_memory_allocated(d) if d.type=='cuda' else None);hist.append(row);dump(out/'history.json',hist)
        with (out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(hist)
        p=out/f'epoch_{epoch:03d}_valdice_{score:.6f}.pth';ranked.append((score,epoch,p));ranked.sort(key=lambda z:(-z[0],z[1]));keep=ranked[:a.topn]
        if any(q==p for _,_,q in keep):atomic_save(dict(model=m.state_dict(),config=c,epoch=epoch,iteration=it,val_dice=score),p)
        for _,_,q in ranked[a.topn:]:
            if q.exists():q.unlink()
        ranked=keep;dump(out/'topn.json',[dict(val_dice=v,epoch=e,checkpoint=q.name,selection_split='val') for v,e,q in ranked]);dump(out/'best.json',dict(checkpoint=ranked[0][2].name));logging.info('epoch=%s best=%s',row,ranked[0][2])
    logging.info('finished best=%s',ranked[0][2]);print('BEST_CHECKPOINT='+str(ranked[0][2]),flush=True)

def test(a):
    d=torch.device(a.device)
    if d.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if getattr(a,'png_stride',1)<1 or getattr(a,'max_png_slices',0)<0 or a.limit<0:raise ValueError('Invalid PNG stride/limit or case limit')
    if a.overlay:check_overlay()
    path=Path(a.checkpoint).resolve();q=torch.load(path,map_location='cpu',weights_only=True);c=q['config']
    if c['dataset']!=a.dataset:raise ValueError('Dataset mismatch')
    if a.phase=='test' and (c['smoke'] or a.limit):raise ValueError('Formal test disallows smoke checkpoint / truncation')
    if a.phase=='test' and json.loads((path.parent/'best.json').read_text())['checkpoint']!=path.name:raise ValueError('Test only validation-selected best')
    s,fp=state(c)
    if fp!=c['split_sha256']:raise ValueError('Split fingerprint changed')
    m=build(c);m.load_state_dict(q['model'],strict=True);m=m.to(d);out=Path(a.out).expanduser().resolve() if a.out else test_path(path,a.phase,getattr(a,'output_root',None));out.mkdir(parents=True,exist_ok=False);log_file=log_setup(out,a.phase,c);print('RUN_DIR='+str(out),flush=True);dump(out/'test_config.json',dict(config=c,checkpoint=str(path),checkpoint_sha256=sha_file(path),epoch=q['epoch'],val_dice=q['val_dice'],phase=a.phase,run_dir=str(out),log_file=log_file));evaluate(m,c,s,d,a.phase,out,a.limit,a.overlay,png_stride=getattr(a,'png_stride',1),max_png_slices=getattr(a,'max_png_slices',0))

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare-synapse');q.add_argument('--data-root',default=str(DATA/'Synapse'));q.add_argument('--out',default=str(SYNAPSE_SPLIT));q.add_argument('--val-cases',type=int,required=True);q.add_argument('--seed',type=int,default=2222)
    q=sub.add_parser('train');q.add_argument('--dataset',choices=['Synapse','ACDC'],required=True)
    for n in ('data-root','split','val-volume-dir','raw-img-dir','label-map-source','pretrained'):q.add_argument('--'+n)
    q.add_argument('--val-mode',choices=['verified_volume','listed_slices'],default='verified_volume');q.add_argument('--out',help='explicit run directory override');q.add_argument('--output-root',help='base of hyperparameter directories');q.add_argument('--print-run-dir',action='store_true',help='print proposed unique path without creating it or opening data');q.add_argument('--size',type=int,default=224);q.add_argument('--batch',type=int,default=24);q.add_argument('--lr',type=float);q.add_argument('--seed',type=int,default=1234);q.add_argument('--workers',type=int,default=8);q.add_argument('--device',default='cuda');q.add_argument('--topn',type=int,default=3);q.add_argument('--amp',action='store_true');q.add_argument('--smoke',action='store_true');q.add_argument('--random-init',action='store_true');q.add_argument('--max-batches',type=int,default=0);g=q.add_mutually_exclusive_group();g.add_argument('--epochs',type=int);g.add_argument('--iterations',type=int)
    q=sub.add_parser('test');q.add_argument('--dataset',choices=['Synapse','ACDC'],required=True);q.add_argument('--checkpoint',required=True);q.add_argument('--out',help='explicit result directory');q.add_argument('--output-root',help='override checkpoint-local test_results');q.add_argument('--phase',choices=['val','test'],default='test');q.add_argument('--device',default='cuda');q.add_argument('--limit',type=int,default=0);q.add_argument('--overlay',action='store_true');q.add_argument('--png-stride',type=int,default=1);q.add_argument('--max-png-slices',type=int,default=0)
    q=sub.add_parser('render');q.add_argument('--dataset',choices=['Synapse','ACDC'],required=True);q.add_argument('--predictions',required=True);q.add_argument('--png-stride',type=int,default=1);q.add_argument('--max-png-slices',type=int,default=0)
    a=p.parse_args()
    if a.cmd=='prepare-synapse':print(make_split(a.data_root,a.out,a.val_cases,a.seed))
    elif a.cmd=='train':
        if a.print_run_dir:print(Path(a.out).expanduser().resolve() if a.out else training_path(a,ROOT))
        else:train(a)
    elif a.cmd=='render':render_directory(a.predictions,a.dataset,a.png_stride,a.max_png_slices)
    else:test(a)
if __name__=='__main__':main()
