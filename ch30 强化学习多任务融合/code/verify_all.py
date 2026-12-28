"""Execute current paper normal/boundary paths in an isolated copy, then tests."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def validate_report(payload, citation):
    if payload.get('status') != 'ok' or payload.get('paper') != citation:
        raise ValueError(f'invalid paper/status: {citation}')
    metrics = payload.get('metrics', {})
    if not metrics or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in metrics.values()):
        raise ValueError(f'nonfinite or missing metrics: {citation}')
    training = payload.get('training', {})
    for key in ['steps', 'parameter_delta']:
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'no actual training {key}: {citation}')


def verify(root):
    manifest = json.loads((root/'paper-coverage.json').read_text())
    if manifest.get('version') != 1 or manifest.get('chapter') != 30:
        raise ValueError('invalid coverage version/chapter')
    results = []
    environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    with tempfile.TemporaryDirectory(prefix='ch30-independent-runs-') as directory:
        work = Path(directory)/'code'
        shutil.copytree(root, work, ignore=shutil.ignore_patterns('__pycache__', '.venv', 'venv', '*.pt', '*.npz'))
        for paper in manifest['papers']:
            if paper['status'] != 'implemented':
                raise ValueError(f'paper not implemented: {paper["citation"]}')
            for run in paper['runs']:
                start = time.monotonic()
                result = subprocess.run([sys.executable, '-B', *run['argv']], cwd=work,
                                        env=environment, capture_output=True, text=True,
                                        timeout=run['timeout'])
                output = result.stdout+result.stderr
                if result.returncode != run['expected_exit'] or (run.get('output_contains') and run['output_contains'] not in output):
                    raise ValueError(f'{paper["citation"]} {run["argv"]}: exit={result.returncode}; {output[-2000:]}')
                row = {'paper': paper['citation'], 'kind': run['kind'], 'argv': run['argv'],
                       'exit': result.returncode, 'seconds': time.monotonic()-start}
                if run['kind'] == 'normal':
                    payload = json.loads(result.stdout.strip().splitlines()[-1])
                    validate_report(payload, paper['citation']); row['result'] = payload
                results.append(row)
                print(f'PASS {paper["citation"]} {run["kind"]}: {" ".join(run["argv"])}', flush=True)
        result = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', '.', '-p', 'test*.py'],
                                cwd=work, env=environment, capture_output=True, text=True, timeout=60)
        print(result.stdout+result.stderr, end='', flush=True)
        if result.returncode: raise ValueError('mathematical/gradient unit tests failed')
    return {'status': 'ok', 'papers': len(manifest['papers']), 'sections': len(manifest['sections']),
            'normal_paths': sum(r['kind']=='normal' for r in results),
            'boundary_paths': sum(r['kind']=='boundary' for r in results), 'runs': results,
            'tests': result.stdout+result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Write the results of this execution only')
    args = parser.parse_args()
    try:
        result = verify(Path(__file__).resolve().parent)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in {'runs', 'tests'}}, allow_nan=False))
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == '__main__': main()
