"""Run the full acceptance suite with the same independent status protocol."""
import argparse
from pathlib import Path
import subprocess
import re
import sys
import time

from process_monitor import Monitor


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--monitor',type=Path,required=True)
    parser.add_argument('--pattern',default='test*.py')
    parser.add_argument('--cpu-only',action='store_true')
    args=parser.parse_args()
    args.monitor.mkdir(parents=True,exist_ok=True)
    with Monitor(args.monitor,'dev_diagnostic_tests') as monitor:
        monitor.update(total=0,phase=f"{'CPU-only selected' if args.cpu_only else 'Unittest'} suite: {args.pattern}; total not yet measured")
        with (args.monitor/'stdout.log').open('w',encoding='utf-8') as out, (args.monitor/'stderr.log').open('w',encoding='utf-8') as err:
            import os
            env=dict(os.environ)
            if args.cpu_only:
                env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
            process=subprocess.Popen([sys.executable,'-m','unittest','discover','-s','tests','-p',args.pattern,'-v'],stdout=out,stderr=err,env=env)
            try:
                while process.poll() is None:
                    if monitor.stopping():
                        process.terminate()
                        process.wait()
                        raise InterruptedError('Test suite stopped')
                    time.sleep(1)
                    lines=(args.monitor/'stderr.log').read_text(encoding='utf-8',errors='replace').splitlines()
                    monitor.update(completed=sum(line.endswith(' ... ok') for line in lines),unit='tests',
                                   current_file=lines[-1] if lines else 'Initializing unittest')
                if process.returncode:
                    raise RuntimeError(f'Acceptance suite failed: exit {process.returncode}')
                payload=(args.monitor/'stderr.log').read_text(encoding='utf-8',errors='replace')
                count=re.search(r'Ran (\d+) tests?',payload)
                if count:
                    monitor.update(total=int(count.group(1)),completed=int(count.group(1)),unit='tests')
                monitor.event('all_tests_passed')
            finally:
                if process.poll() is None:
                    process.terminate();process.wait()


if __name__=='__main__':
    main()
