"""Ship the exact signed commit and ops bytes to a new t_a800 checkout, once."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
COMMIT='02fc567318d972e1f6fc80f32b46b12039db5e4f'
PARENT='17c0eaa3db84a92bf6b9b0141403f9212e9c45fc'
BASE='/AIRvePFS/dair/zcy-data/nfl-trajectory'


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    receipt=HERE/'ops_remote_receipt.json'
    if receipt.exists():
        raise FileExistsError(receipt)
    tmp=ROOT/'tests/.tmp'
    tmp.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as work:
        work=Path(work); repo=work/'bundle.git'; bundle=work/'signed.bundle'
        run(['git','init','--bare','--quiet',str(repo)])
        # Refer to existing local objects without copying the complete source history.
        (repo/'objects/info/alternates').write_text(str(Path(subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-path','objects'],cwd=ROOT,text=True).strip()))+'\n')
        run(['git','update-ref','refs/heads/signed',COMMIT],cwd=repo)
        run(['git','bundle','create',str(bundle),'refs/heads/signed','^'+PARENT],cwd=repo)
        deploy=HERE/'ops_deploy.py';controller=HERE/'ops_controller.py'
        bh,ch,dh=sha(bundle),sha(controller),sha(deploy)
        package='role-02fc567-'+ch[:12]
        remote=BASE+'/delivery/'+package
        ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','t_a800']
        run(ssh+[shlex.join(['mkdir',remote])])
        run(['scp','-q','-o','BatchMode=yes',str(bundle),str(controller),str(deploy),'t_a800:'+remote+'/'])
        cmd=[BASE+'/envs/neural/bin/python',remote+'/ops_deploy.py',package,bh,ch,dh]
        result=run(ssh+[shlex.join(cmd)],capture_output=False,stdout=subprocess.PIPE,text=True)
        record=json.loads(result.stdout)
        with receipt.open('x') as f:
            json.dump(record,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        print(json.dumps(record,indent=2))


if __name__=='__main__':main()
