"""Run outside C:\\BR1. Collect source only. No edits to input, robot commands, Git or push."""
import argparse, base64, datetime, hashlib, io, json, os, re, subprocess, sys, zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

def allowed(k):
    p=PurePosixPath(k)
    if (not k or k.startswith('/') or '\\' in k or ':' in k or '..' in p.parts
        or any(PureWindowsPath(x).is_reserved() or x.endswith((' ','.')) for x in p.parts)):
        return False
    if k in ('.gitignore','examples/synthetic_raw200.csv','examples/costmap_sample/local_grid_costmap.npz'):
        return True
    if any(x.lower() in ('runs','logs','log','build','install','dist','node_modules','venv','__pycache__','env','out')
           or x.startswith('.') or re.search('backup|secret|credential|password|private_key|_bak|[.]bak',x,re.I)
           for x in p.parts):
        return False
    return p.suffix.lower() in ('.code-workspace','.py','.pyi','.c','.h','.cpp','.hpp','.ino','.toml','.sh','.ps1','.bat','.cmd','.xml','.urdf','.xacro','.stl','.obj','.yaml','.yml','.md','.rst','.txt','.css','.html','.js','.json','.ini','.cfg','.launch','.msg','.srv','.cmake','.lock') or p.name in ('LICENSE','Makefile','Dockerfile') or (p.suffix=='.png' and p.parts[0] in ('docs','examples'))

def collect(root):
    if not (root/'scripts').is_dir():
        raise SystemExit('Expected scripts in '+str(root))
    data={}
    for folder,dirs,files in os.walk(root,followlinks=False):
        f=Path(folder)
        dirs[:]=[x for x in dirs if allowed((f/x/'x.py').relative_to(root).as_posix()) and not (f/x).is_symlink()]
        for name in files:
            q=f/name
            k=q.relative_to(root).as_posix()
            if not allowed(k) or q.is_symlink() or not q.is_file():
                continue
            if q.stat().st_size>40*1024**2:
                raise SystemExit('Review oversized source: '+k)
            data[k]=q.read_bytes()
    return data

def remote():
    data=collect(Path.home()/'BR1_MPPI')
    # Include the local SDK source change for private review outside the Git tree.
    sdk=Path.home()/'YDLidar-SDK'
    if (sdk/'.git').exists():
        for name,args in [('sdk.patch',['diff','--ignore-space-at-eol','HEAD','--','src/YDlidarDriver.cpp']),
                          ('sdk_commit.txt',['rev-parse','HEAD'])]:
            r=subprocess.run(['git','-C',str(sdk),*args],stdout=subprocess.PIPE)
            if not r.returncode:
                data['__private__/'+name]=r.stdout
    print(json.dumps({k:base64.b64encode(v).decode() for k,v in data.items()}))

def get_remote(host):
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*',host):
        raise SystemExit('Expected user@host')
    raw=subprocess.run(['ssh','-T',host,'python3 - --remote-reader'],
                       input=Path(__file__).read_bytes(),stdout=subprocess.PIPE,check=True).stdout
    return {k:base64.b64decode(v,validate=True) for k,v in json.loads(raw).items()
            if allowed(k) or k in ('__private__/sdk.patch','__private__/sdk_commit.txt')}

def save(root,k,b):
    f=root/k
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('xb') as stream:
        stream.write(b)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pc',required=True,type=Path)
    ap.add_argument('--jetson')
    ap.add_argument('--out',type=Path,default=Path.home()/'Downloads')
    a=ap.parse_args()
    base=Path(__file__).resolve().parent/'BR1'
    out=a.out.resolve()/('BR1_export_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for root in (base,a.pc.resolve()):
        if root in out.parents or root==out:
            raise SystemExit('Use an output directory outside both sources')
    sources={'base':collect(base),'pc':collect(a.pc.resolve())}
    if a.jetson:
        sources['jetson']=get_remote(a.jetson)
    dest=out/'repo'
    out.mkdir(parents=True,exist_ok=False)
    report={}
    blocked=[]
    keys=sorted(set().union(*sources.values()))
    if len({k.casefold() for k in keys})!=len(keys):
        raise SystemExit('Case-insensitive filename conflict. Check input filenames.')
    for k in keys:
        versions={n:d[k] for n,d in sources.items() if k in d}
        chosen=list(versions)[-1]
        if k in ('README.md','.gitignore','perception/br1_map_review.py','perception/test_br1_review.py') or k.startswith('docs/'):
            if 'base' in versions:
                chosen='base'
        if k=='perception/run_perception.py' and 'jetson' not in versions and 'robot_x' not in versions[chosen].decode(errors='ignore'):
            chosen='base'
        for n,b in versions.items():
            if n!=chosen and b!=versions[chosen]:
                save(out/'private'/n,k,b)
        data=versions[chosen]
        private=k.startswith('__private__/') or re.search(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[0-9A-Za-z]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}',data)
        if private:
            save(out/'private'/'review',k,data)
            blocked.append(k)
        else:
            save(dest,k,data.replace(b'172.27.58.43',b'JETSON_HOST') if k.endswith('.md') else data)
        report[k]={'selected':chosen,'source_sha256':{n:hashlib.sha256(v).hexdigest() for n,v in versions.items()}}
    required=['perception/'+n+'.py' for n in ('csv_pose_adapter','costmap','run_costmap','global_mapping','costmap_dashboard')]
    missing=[k for k in required if not (dest/k).is_file()]
    errors=[]
    with zipfile.ZipFile(out/'BR1_GitHub.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.rglob('*')):
            if f.is_file():
                if f.suffix=='.py':
                    try:
                        compile(f.read_bytes(),str(f),'exec')
                    except (ValueError,SyntaxError) as e:
                        errors.append(str(e))
                z.write(f,f.relative_to(dest).as_posix())
    with zipfile.ZipFile(out/'BR1_GitHub.zip') as z:
        if z.testzip(): raise SystemExit('ZIP integrity failure')
    info=dict(sources=list(sources),missing=missing,private_only=blocked,compile_errors=errors,files=report)
    (out/'review.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    print('Output:',out,'\nMissing:',missing,'\nPrivate:',blocked,'\nSyntax errors:',errors)
    print('Review repo/ and review.json before uploading. Never upload private/.')
    if errors or missing:
        print('PARTIAL export. Do not label this as the complete live deployment.')

if __name__=='__main__':
    if sys.argv[1:]==['--remote-reader']:
        remote()
    else:
        main()
