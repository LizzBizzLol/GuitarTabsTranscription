"""Explicitly authorized 30-to-45h operational extension; scientific identity unchanged."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from pathlib import Path
import time

from audio_utils import atomic_json_save
from dev_architecture_train import ensure_files,keep_awake
from dev_architecture_pilot import acceptance_tests
from dev_training import project_event
from experiment_runner import stage_logs
from packed_dataset import sha256
from process_monitor import Monitor,read_json_snapshot,alive
from weekly_protocol import GPUBudget,build_folds,fingerprint
from weekly_real_audio import Queue,PROJECT,pin

LIMIT=45*3600
RESERVE=3*3600

def extension_forecast(pilot,used):
    forecast=pilot['forecast_seconds']
    if forecast<=0 or used<0:raise ValueError('Invalid forecast/accounting')
    return dict(complete=True,forecast_seconds=forecast,used_gpu_seconds=used,limit_seconds=LIMIT,
                reserve_seconds=RESERVE,fits_budget=used+forecast<=LIMIT-RESERVE,
                reason='User explicitly authorized45h after the original30h admission stopped')

def register_extension(folder):
    """Never change the original identity, old budget, Test receipts or GPU usage."""
    old=read_json_snapshot(folder/'gpu_budget.json')
    if old['limit_seconds']!=30*3600 or old['active']:
        raise ValueError('Original30h worker must be stopped before extension')
    receipt=folder/'budget_extension45.json'
    sources={str(folder/n):sha256(folder/n) for n in ('identity.json','gpu_budget.json',
             'dev_final_evaluate/report.json','guitarset_transfer_complete/report.json','guitarset_cv_pilot/report.json')}
    code={str(Path(__file__).resolve()):sha256(__file__)}
    registration=dict(from_hours=30,to_hours=45,carried_seconds=old['used_seconds'],
                      original_sources=sources,extension_code=code,
                      authorization='Liza: proceed; I will pause when needed, checkpoints exist,18 October2026')
    pin(receipt,registration)
    target=folder/'gpu_budget_45h.json'
    if not target.exists():
        atomic_json_save(dict(used_seconds=old['used_seconds'],limit_seconds=LIMIT,active=False,
                             predecessor=str(folder/'gpu_budget.json')),target)
    current=read_json_snapshot(target)
    if current['used_seconds']<old['used_seconds'] or current['limit_seconds']!=LIMIT:
        raise ValueError('Budget carry/reset violation')
    return registration,GPUBudget(target,limit_seconds=LIMIT)

class ExtensionBudget(GPUBudget):
    @contextmanager
    def measure(self):
        if self.expired():raise InterruptedError('45h GPU budget exhausted')
        with super().measure():yield

class ExtendedQueue(Queue):
    def __init__(self,config,parent,attempt):
        super().__init__(config,parent,attempt)
        self.extension,self.budget=register_extension(self.folder)
        self.budget=ExtensionBudget(self.folder/'gpu_budget_45h.json',limit_seconds=LIMIT)
        self.identity=read_json_snapshot(self.folder/'identity.json')
        if self.identity['config']!=config:raise ValueError('Original scientific configuration changed')
    def check(self):
        if self.stop():raise InterruptedError('Weekly queue stopped or45h budget exhausted; checkpoint retained')
    def guard(self):
        super().guard()
        ensure_files(self.extension['original_sources']);ensure_files(self.extension['extension_code'])
    def report_stage(self,folder,result):
        from next_stage_report import pdf_report
        with self.task('report45/'+folder.name) as m:
            text=[f'Этап {folder.name}; complete={result.get("complete",False)}. Использовано {self.budget.used/3600:.2f}/45 GPU-часов.',
                  'Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.',
                  'GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.',
                  'Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.']
            for row in result.get('variants',[]):
                metrics=row['metrics'];text.append(f"{row['variant']['id']}: active F1={metrics['aggregate']['active_f1']:.4f}; loss={metrics['loss']:.4f}; кадров={metrics['frames']}.")
            summary=result.get('summary',result.get('primary',{}))
            for name,row in summary.get('models',{}).items():
                text.append(f"{name}: mean performer F1={row['macro_performer_f1']:.4f},95% paired bootstrap [{row['ci95'][0]:.4f};{row['ci95'][1]:.4f}].")
            text += ['Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.',
                     'Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.']
            sections=[dict(title='GuitarSet | продление бюджета45ч',text=text[i:i+10]) for i in range(0,len(text),10)]
            pdf_report(folder,'GuitarSet |45h extension',sections)
            (folder/'REPORT.md').write_text('\n\n'.join(text),encoding='utf-8')
            atomic_json_save(dict(report='report.json',pdf='REPORT.pdf',previews='pdf_preview',
                                 scientific_identity=str(self.folder/'identity.json'),
                                 budget_authorization=str(self.folder/'budget_extension45.json')),folder/'sources.json')
            m.update(completed=1,total=1,last_success=str(folder/'REPORT.pdf'))
    def run(self):
        with __import__('workflow_lock').waiting_workflow_lease(self.root,'weekly_real_audio45',self.parent),keep_awake():
            tests=self.folder/'extension45_tests';tests.mkdir(exist_ok=True)
            with self.budget.measure():acceptance_tests(tests,self.parent)
            self.guard()
            # Completed scientific stages are audited and reused WITHOUT another inference/export.
            for stage,count in (('dev_final_evaluate',18),('guitarset_transfer_complete',12)):
                report=read_json_snapshot(self.folder/stage/'report.json')
                if not report['complete'] or len(report['variants'])!=count:raise ValueError('Completed stage missing')
                self.parent.event('completed_stage_reused',stage=stage,variants=count)
            pilot=read_json_snapshot(self.folder/'guitarset_cv_pilot/report.json')
            if not pilot['complete'] or len(pilot['reports'])!=6:raise ValueError('All six completed pilots required')
            for row in pilot['reports']:
                target=self.folder/'guitarset_cv_pilot/fold00'/row['model']
                if sha256(target/'last_checkpoint.pt')!=read_json_snapshot(target/'stop_resume_verified.json')['checkpoint']:
                    raise ValueError('Completed pilot changed')
            data,packed,records=self.guitarset()
            try:
                protocol=build_folds(records,self.duplicates(records));pin(self.folder/'performer_protocol.json',protocol)
                admission=extension_forecast(pilot,self.budget.used)
                path=self.folder/'extension45_admission.json'
                if path.exists():
                    old=read_json_snapshot(path)
                    if old['limit_seconds']!=LIMIT or old['forecast_seconds']!=pilot['forecast_seconds']:
                        raise ValueError('Extension admission changed')
                    admission=old
                else:
                    atomic_json_save(admission,path)
                if not admission['fits_budget']:raise InterruptedError('Forecast exceeds42h with3h reserve; extension paused')
                result=super().cv_train(data,packed,records,protocol,dict(pilot,fits_budget=True))
                self.guard();ensure_files(read_json_snapshot(self.folder/'guitarset_source_hashes.json'))
                final=dict(complete=True,attempt=self.attempt,gpu_seconds=self.budget.used,gpu_limit_hours=45,
                           primary=result['summary'],stages=['dev_final_evaluate','guitarset_transfer_complete','guitarset_cv_pilot','guitarset_cv_train'],
                           extension=str(self.folder/'budget_extension45.json'),no_further_training=True)
                atomic_json_save(final,self.folder/'report.json');self.report_stage(self.folder,final)
                project_event(f'Weekly45 {self.attempt} complete; final visual PDF review pending; no next training.')
            finally:packed.close();data._lru.clear()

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
        ExtendedQueue(config,parent,args.experiment_id).run()

if __name__=='__main__':main()
