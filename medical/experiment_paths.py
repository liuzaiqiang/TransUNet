"""EMCAD-style experiment directories, without changing training semantics."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import math

MODEL = 'R50-ViT-B_16'

def training_spec(a):
    if a.dataset not in ('Synapse', 'ACDC'):
        raise ValueError('Unsupported dataset')
    lr = float(a.lr if a.lr is not None else .01*a.batch/24)
    if a.batch < 1 or a.size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid batch, size or learning rate')
    if a.epochs is not None and a.iterations is not None:
        raise ValueError('Choose either epochs or iterations')
    if a.smoke:
        key, value = 'smoke_iters', a.max_batches
    elif a.epochs is not None:
        key, value = 'epochs', a.epochs
    else:
        key = 'iters'
        value = a.iterations if a.iterations is not None else (14000 if a.dataset == 'Synapse' else 20000)
    if value < 1:
        raise ValueError('Training budget must be positive')
    return lr, key, value

def run_stamp():
    return datetime.now().strftime('%Y%m%d%H%M%S') + '_' + uuid4().hex[:12]

def parameter_parts(a):
    lr, key, value = training_spec(a)
    return (a.dataset, 'model_'+MODEL, f'img_{a.size}', f'batch_{a.batch}',
            f'{key}_{value}', f'lr_{lr!r}', f'seed_{a.seed}', f'amp_{int(a.amp)}')

def training_path(a, project_root):
    # Smoke and formal outputs never share the default directory.
    root = Path(project_root)/'smoke_runs' if a.smoke else Path(getattr(a,'output_root',None) or Path(project_root)/'model_pth')
    if root.name.lower() == a.dataset.lower():
        root = root.parent
    return root.expanduser().resolve().joinpath(*parameter_parts(a), run_stamp())

def test_path(checkpoint, phase, output_root=None):
    if phase not in ('val','test'):
        raise ValueError('Invalid phase')
    root = Path(output_root).expanduser().resolve() if output_root else Path(checkpoint).expanduser().resolve().parent/'test_results'
    return root / f'{phase}_{run_stamp()}'

def training_log_name(c, run_id):
    key = c.get('budget_kind')
    value = c.get('budget_value')
    if key is None:
        key, value = ('epochs', c['epoch_budget']) if c.get('epoch_budget') else ('iters', c['max_iterations'])
    return (f"train_{c['dataset']}_model_{c['model']}_img_{c['size']}_"
            f"batch_{c['batch']}_{key}_{value}_lr_{c['lr']!r}_"
            f"seed_{c['seed']}_amp_{int(c['amp'])}_{run_id}.log")
