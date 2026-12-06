"""Dashboard-only presentation changes, independent of benchmark code identity."""
import argparse
import time
from pathlib import Path

import process_monitor as monitor


class QueueEstimates(monitor.ProgressEstimates):
    """Use lifetime average for sparse subtask completions, not a 30-second rate."""

    def __init__(self):
        super().__init__()
        self.queue_samples = {}

    def enrich(self, items):
        items = super().enrich(items)
        for item in items:
            if item.get('kind') == 'guitarset_download':
                try:
                    source = monitor.read_json_snapshot(Path(item['directory']).parents[2] / 'guitarset' / 'source.json')
                    done, total, speed, verification = 0, sum(f['size'] for f in source['files']), None, False
                    for entry in source['files']:
                        child = next((c for c in items if Path(c['directory']).parent == Path(item['directory'])
                                      and Path(c['directory']).name == entry['key'].replace('.', '_')), None)
                        if not child:
                            continue
                        if child['state'] == 'completed' or child.get('phase') in ('md5', 'crc'):
                            done += entry['size']
                            verification |= child['state'] == 'running'
                        elif child.get('phase') == 'download':
                            done += min(child.get('completed', 0), entry['size'])
                            if child['state'] == 'running':
                                speed = child.get('display_speed')
                    item.update(unit='bytes', completed=done, total=total,
                                progress_percent=100 * done / total, display_speed=speed,
                                display_eta_seconds=(total-done)/speed if speed and not verification else None,
                                estimate_approximate=False,
                                phase='MD5/CRC: отдельная проверка' if verification else 'Загрузка архивов по байтам')
                except (OSError, ValueError, KeyError, StopIteration):
                    item.update(display_eta_seconds=None, display_speed=None)
                continue
            if item.get('unit') != 'stages':
                continue
            key = (item['directory'], item.get('pid'), item.get('started_at'))
            stamp = item.get('heartbeat', 0)
            previous, paused = self.queue_samples.get(key, (stamp, 0))
            if stamp - previous > 30:
                paused += stamp - previous
            self.queue_samples[key] = (stamp, paused)
            elapsed = max(0, item.get('elapsed_seconds', 0) - paused)
            done = item.get('completed', 0)
            speed = done / elapsed if elapsed > 0 and done > 0 else None
            if item.get('state') != 'running' or stamp < time.time() - 20:
                speed = None
            item['display_speed'] = speed
            item['display_eta_seconds'] = max(0, item.get('total', 0) - done) / speed if speed else None
            item['estimate_approximate'] = True
        active = {(i['directory'], i.get('pid'), i.get('started_at')) for i in items}
        self.queue_samples = {k: v for k, v in self.queue_samples.items() if k in active}
        return items


def page():
    html = monitor.PAGE.replace('SynthTab Monitor', 'GuitarTabs Monitor').replace(
        'SynthTab · Монитор процессов', 'GuitarTabs · Монитор процессов')
    html = html.replace("const stages=", """function displayRate(s){
if(s.display_speed==null)return 'Скорость уточняется';
if(s.unit==='bytes')return `${(s.display_speed/2**20).toFixed(1)} МиБ/с`;
const unit=s.unit==='stages'?'этапов':s.unit==='tracks'?'файлов':s.unit==='frames'?'кадров':'шагов';
let value=s.display_speed,period='с';
if(value<1){value*=60;period='мин';if(value<1){value*=60;period='ч'}}
return `${s.estimate_approximate?'≈ ':''}${value.toFixed(1)} ${unit}/${period}`;
}
const stages=""")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{dev_audit:'Дубли Dev и Full',dev_statistics:'Статистика SynthTab Dev',report:'Отчёт и картинки',dev_pilot:'Пилот SynthTab Dev',dev_pilot_model:'Модель Dev-пилота',dev_packing:'Упаковка Dev',dev_equivalence:'Проверка одинаковых примеров'});\nObject.assign(kindNames,{benchmark:")
    old = "s.display_speed==null?'Скорость уточняется':s.unit==='bytes'?`${(s.display_speed/2**20).toFixed(1)} МиБ/с`:`${s.display_speed.toFixed(1)} ${s.unit==='tracks'?'файлов':s.unit==='frames'?'кадров':'шагов'}/с`"
    html = html.replace(old, 'displayRate(s)')
    html = html.replace('duration(s.display_eta_seconds)','duration(s.queue_eta_seconds??s.display_eta_seconds)')
    html = html.replace("if(s.kind==='verify'", "if(s.kind==='dev_training_model'){add(cells[2],`Эпоха ${s.epoch||1}/5 · батч ${s.batch||0}/${s.total_batches||'—'}`);if(Number.isFinite(s.loss))add(cells[2],`Train loss: ${s.loss.toFixed(4)}`);if(s.validation)add(cells[2],`Val F1: ${s.validation.active_f1.toFixed(4)}`);if(Number.isFinite(s.ram_bytes))add(cells[4],`RAM ${(s.ram_bytes/2**30).toFixed(2)} ГиБ`);if(s.phase==='validation')add(cells[2],`Val: ${fmt(s.validation_completed||0)} / ${fmt(s.validation_total)}`);}\nif(s.kind==='verify'")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{dev_train:'Обучение Dev: очередь',dev_training_model:'Обучение Dev: модель'});\nObject.assign(kindNames,{benchmark:")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{dev_diagnostics:'Диагностика Dev: очередь',dev_diagnostic_task:'Проверка Dev',dev_diagnostic_tests:'Тесты диагностики'});\nObject.assign(kindNames,{benchmark:")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{guitarset_download:'Загрузка GuitarSet',guitarset_prepare:'Подготовка GuitarSet',guitarset_extract:'Проверка и распаковка GuitarSet',dev_error_examples:'Аудио и ошибки Dev',dev_lr_trial:'Обучение Dev: LR=0.0003'});\nObject.assign(kindNames,{benchmark:")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{research_prepare:'Подготовка исследований: очередь',research_guitarset_protocol:'Протокол GuitarSet',research_architecture_specs:'Схемы U-Net++ и LinkNet',research_lab_catalog:'Материалы лабораторной'});\nObject.assign(kindNames,{benchmark:")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{dev_regularization_trial:'Регуляризация Dev: WD=0.0001'});\nObject.assign(kindNames,{benchmark:")
    html = html.replace("Object.assign(kindNames,{benchmark:", "Object.assign(kindNames,{dev_architecture_train:'Dev: U-Net++ и LinkNet, полная очередь',dev_architecture_pilot:'U-Net++ и LinkNet: пилоты',dev_architecture_model:'Новая архитектура: Dev-пилот',guitarset_evaluate:'GuitarSet: внешняя оценка',guitarset_eval_check:'GuitarSet: проверка источников',guitarset_eval_model:'GuitarSet: замороженная модель'});\nObject.assign(kindNames,{benchmark:")
    html = html.replace("if(s.kind==='verify'", "if(s.kind==='guitarset_eval_model'){if(Number.isFinite(s.ram_bytes))add(cells[4],`RAM ${(s.ram_bytes/2**30).toFixed(2)} ГиБ`);add(cells[2],`Трек ${s.track||0}/${s.total_tracks||357}`);}\nif(s.kind==='verify'")
    html = html.replace("if(s.kind==='verify'", "if(s.kind==='dev_regularization_trial'&&s.state==='waiting'){add(cells[0],'Ждёт завершения LR=0.0003 и отчёта');add(cells[2],'Затем: четыре модели, пять эпох, ориентир 8–10 ч');}\nif(s.kind==='verify'")
    html = html.replace("if(s.kind==='verify'", "if(s.kind?.startsWith('research_')){if(Number.isFinite(s.ram_bytes))add(cells[4],`RAM ${(s.ram_bytes/2**30).toFixed(2)} ГиБ / 2 ГиБ`);add(cells[0],s.phase||'CPU-подготовка');}\nif(s.kind==='verify'")
    html = html.replace("if(s.kind==='verify'", "if(s.kind==='guitarset_prepare'&&Number.isFinite(s.ram_bytes))add(cells[4],`RAM ${(s.ram_bytes/2**30).toFixed(2)} ГиБ`);\nif(s.kind==='verify'")
    html = html.replace("s.progress_percent==null?'—'", "s.progress_percent==null?'Оценка уточняется'")
    html = html.replace('p.value=s.progress_percent||0;', "if(s.progress_percent!=null)p.value=s.progress_percent;")
    html = html.replace("if(s.kind==='verify'", "if(s.kind==='dev_diagnostic_task'){add(cells[0],s.phase||'Проверка');if(Number.isFinite(s.ram_bytes))add(cells[4],`RAM ${(s.ram_bytes/2**30).toFixed(2)} ГиБ`);if(Number.isFinite(s.free_gpu_bytes))add(cells[4],`VRAM свободно ${(s.free_gpu_bytes/2**20).toFixed(0)} МиБ`);}\nif(s.kind==='verify'")
    html = html.replace("add(cells[3],eta,'div','primary');", "add(cells[3],eta,'div','primary');if(s.queue_eta_seconds!=null)add(cells[3],`Вся очередь: ${duration(s.queue_eta_seconds)}`);if(s.epoch_eta_seconds!=null)add(cells[3],`Эпоха: ${duration(s.epoch_eta_seconds)}`);if(s.eta_source)add(cells[3],s.kind==='dev_regularization_trial'&&s.state==='waiting'?'Ориентир: ожидание + около 9 ч нового опыта':'Текущая модель: замер; следующие: предыдущий опыт');")
    html = html.replace("add(cells[3],eta,'div','primary');", "add(cells[3],eta,'div','primary');if(s.unit==='stages')add(cells[3],'Примерно по среднему времени этапов');")
    return html


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    monitor.PAGE = page()
    monitor.ProgressEstimates = QueueEstimates
    monitor.serve(args.root, args.port)
