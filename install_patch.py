"""Install additive files into the exact requested local Git branch, without committing/pushing."""
from pathlib import Path
import argparse, subprocess, shutil
SOURCE=Path(__file__).resolve().parent
EXPECTED='02ef0010b36eb8328b5e689eadaf613602edf9b8'
BRANCH='codex_deal_1'
DOCS=['PAPER_CODE_AUDIT.md','REPRODUCTION_CONFIG.md','CHANGELOG_REPRODUCTION.md','DATASET_ADAPTATION.md','SMOKE_TEST_REPORT.md','HOW_TO_RUN.md','requirements-medical.txt','test_results_cpu.txt']
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--apply',action='store_true');a=p.parse_args();r=Path(a.repo).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(r),*args],text=True).strip()
    if git('rev-parse','--show-toplevel')!=str(r):raise SystemExit('Specify repository root')
    if git('rev-parse','HEAD')!=EXPECTED or git('branch','--show-current')!=BRANCH:raise SystemExit(f'Refused: expected {BRANCH} at {EXPECTED}. Do not reset existing work; review changes first.')
    paths=[Path(x) for x in DOCS]
    for name in ['medical','sh','tests']:
        paths.extend(x.relative_to(SOURCE) for x in (SOURCE/name).rglob('*') if x.is_file() and '__pycache__' not in x.parts)
    collisions=[str(x) for x in paths if (r/x).exists() or (r/x).is_symlink() or any(z.is_symlink() for z in (r/x).parents if z!=r)]
    if collisions:raise SystemExit('Refused: existing destination or symlink: '+', '.join(collisions))
    original=r/'datasets/dataset_synapse.py'
    if git('hash-object',str(original))!='c5d0de1a99f8ca46851f51e45570d4ddc8fbff09':raise SystemExit('Refused: original Synapse loader differs; preserve local edits')
    old=original.read_text();new=old.replace('from scipy.ndimage.interpolation import zoom','from scipy.ndimage import zoom').replace("self.sample_list = open(os.path.join(list_dir, self.split+'.txt')).readlines()", "with open(os.path.join(list_dir, self.split+'.txt'), encoding='utf-8') as f:\n            self.sample_list = f.readlines()").replace("data = np.load(data_path)\n            image, label = data['image'], data['label']", "with np.load(data_path, allow_pickle=False) as data:\n                image, label = data['image'], data['label']").replace("data = h5py.File(filepath)\n            image, label = data['image'][:], data['label'][:]", "with h5py.File(filepath, 'r') as data:\n                image, label = data['image'][:], data['label'][:]")
    if new==old or 'with h5py.File' not in new or 'with np.load' not in new:raise SystemExit('Legacy loader patch not matched')
    compile(new,str(original),'exec')
    print(('UPDATE ' if a.apply else 'CHECK UPDATE ')+'datasets/dataset_synapse.py')
    for x in paths:print(('ADD ' if a.apply else 'CHECK ')+str(x))
    if a.apply:
        for x in paths:(r/x).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(SOURCE/x,r/x)
        original.write_text(new,encoding='utf-8')
        print('Installed medical files and resource fix. No Git commit or push was performed.')
    else:print('Dry run only. Repeat with --apply after review.')
if __name__=='__main__':main()
