"""Run every independent chapter script in a separate CPU process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ENTRIES = {'ch01_multitask/snr.py': ['snr_trans', 'snr_aver'], 'ch01_multitask/adatt.py': ['adatt_sp', 'adatt'], 'ch01_multitask/stem.py': ['stem'], 'ch01_multitask/home.py': ['home'], 'ch01_multitask/esmm.py': ['esmm'], 'ch01_multitask/escm2.py': ['escm2_ips', 'escm2_dr'], 'ch01_multitask/dcmt.py': ['dcmt'], 'ch02_task_relations/dmt.py': ['dmt'], 'ch02_task_relations/aitm.py': ['aitm'], 'ch02_task_relations/resflow.py': ['resflow', 'resflow_monotonic'], 'ch02_task_relations/task_attention.py': ['task_attention'], 'ch03_multiscenario/hmoe.py': ['hmoe'], 'ch03_multiscenario/star.py': ['star'], 'ch03_multiscenario/hierrec.py': ['hierrec'], 'ch03_multiscenario/ads.py': ['ads'], 'ch03_multiscenario/mlora.py': ['mlora'], 'ch03_multiscenario/multilora.py': ['multilora'], 'ch03_multiscenario/aft.py': ['aft'], 'ch03_multiscenario/sass.py': ['sass'], 'ch04_joint_modeling/m2m.py': ['m2m'], 'ch04_joint_modeling/aesm2.py': ['aesm2'], 'ch04_joint_modeling/hinet.py': ['hinet'], 'ch04_joint_modeling/m3oe.py': ['m3oe'], 'ch04_joint_modeling/mmfi.py': ['mmfi', 'mmfi_hard'], 'ch05_optimization/uncertainty.py': ['uncertainty'], 'ch05_optimization/gradnorm.py': ['gradnorm'], 'ch05_optimization/famo.py': ['famo'], 'ch05_optimization/mgda.py': ['mgda', 'mgda_ub'], 'ch05_optimization/pcgrad.py': ['pcgrad'], 'ch05_optimization/cagrad.py': ['cagrad']}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--steps',type=int,default=20)
    args=parser.parse_args()
    if args.steps<1:parser.error('steps must be positive')
    root=Path(__file__).resolve().parent
    total=0
    for script,expected in ENTRIES.items():
        command=[sys.executable,str(root/script),'--steps',str(args.steps)]
        if args.smoke:command.append('--smoke')
        result=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=120)
        if result.returncode:raise RuntimeError(script+'\n'+result.stderr)
        reports=[json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        if [item['method'] for item in reports]!=expected:raise AssertionError((script,reports))
        for item in reports:
            item['entry']=script
            print(json.dumps(item,ensure_ascii=False),flush=True)
        total+=len(reports)
    print(f'Verified {len(ENTRIES)} independent scripts and {total} variants.',file=sys.stderr)

if __name__=='__main__':main()
