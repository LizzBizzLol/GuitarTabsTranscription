"""Initialize immutable manifest paths when resuming an authorized45h queue."""
import argparse
from pathlib import Path
from weekly_budget_extension import ExtendedQueue
from weekly_real_audio import PROJECT,pin
from packed_dataset import sha256
from dev_architecture_train import ensure_files
from process_monitor import Monitor,read_json_snapshot,alive
from experiment_runner import stage_logs

class ResumeQueue(ExtendedQueue):
    def __init__(self,config,parent,attempt):
        super().__init__(config,parent,attempt)
        self.gs_manifest=self.root/'guitarset/prepared_precision_v2/manifest.json'
        self.dev_manifest=self.root/'dev/prepared/manifest.json'
        self.runtime_code={str(Path(__file__).resolve()):sha256(__file__)}
        pin(self.folder/'extension45_runtime_v2.json',dict(code=self.runtime_code,
            original_extension_code=self.extension['extension_code'],
            correction='Initialize manifest paths omitted in read-only resume; original scientific identity and receipts unchanged'))
    def guard(self):
        super().guard();ensure_files(self.runtime_code)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default=str(PROJECT/'weekly_real_audio_config.json'))
    p.add_argument('--experiment-id',required=True);p.add_argument('--stop',action='store_true');args=p.parse_args()
    config=read_json_snapshot(args.config);directory=Path(config['root'])/'monitors/weekly_real_audio/all'
    directory.mkdir(parents=True,exist_ok=True)
    if args.stop:(directory/'stop.request').touch();return
    if (directory/'status.json').exists():
        old=read_json_snapshot(directory/'status.json')
        if old['state'] in ('running','waiting') and alive(old['pid']):raise ValueError('Weekly worker already running')
    with Monitor(directory,'weekly_real_audio',gpu_limit_hours=45) as parent,stage_logs(directory):
        ResumeQueue(config,parent,args.experiment_id).run()

if __name__=='__main__':main()
