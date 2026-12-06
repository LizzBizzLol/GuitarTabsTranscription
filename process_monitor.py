"""Independent heartbeat files and a loopback-only read-only dashboard."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from collections import deque

from audio_utils import atomic_json_save, external_path


def read_json_snapshot(path):
    """Use permissive Windows sharing and close the handle before JSON decoding."""
    if os.name != "nt":
        return json.loads(Path(path).read_text(encoding="utf-8"))
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                                  ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = kernel.CreateFileW(str(Path(path)), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY)
    except BaseException:
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(handle)
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        payload = stream.read()
    return json.loads(payload)


def alive(pid):
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def require_space(path, needed=0, reserve_gib=100):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    if free < needed + reserve_gib * 2**30:
        raise OSError(f"Insufficient disk: free={free}, required={needed}, reserve={reserve_gib} GiB")
    return free


class Monitor:
    def __init__(self, directory, kind, **fields):
        self.directory = external_path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "stop.request").unlink(missing_ok=True)
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.started = time.time()
        self.sample = (self.started, 0)
        self.state = dict(kind=kind, pid=os.getpid(), state="running", started_at=self.started,
                          completed=0, total=0, error=None, **fields)
        self.flush()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def _heartbeat(self):
        try:
            while not self.quit.wait(1):
                self.flush()
        except Exception as exc:
            self.failure = exc

    def flush(self):
        with self.lock:
            now = time.time()
            elapsed = now - self.sample[0]
            if elapsed >= 1:
                # A long sleep invalidates the last speed estimate.
                speed = max(0, self.state["completed"] - self.sample[1]) / elapsed if elapsed < 30 else 0
                self.state["speed"] = speed
                self.state["eta_seconds"] = max(0, self.state["total"] - self.state["completed"]) / speed if speed and self.state["total"] > 0 else None
                self.sample = (now, self.state["completed"])
            self.state.update(heartbeat=now, elapsed_seconds=now - self.started,
                              free_disk_bytes=shutil.disk_usage(self.directory).free)
            atomic_json_save(self.state, self.directory / "status.json")
            self.last_flush = time.monotonic()

    def update(self, **fields):
        if getattr(self, "failure", None):
            raise OSError("Monitor heartbeat write failed") from self.failure
        with self.lock:
            self.state.update(fields)
            if time.monotonic() - self.last_flush >= 1 or "state" in fields:
                self.flush()

    def event(self, message, **fields):
        with self.lock, (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(time=time.time(), message=message, **fields), ensure_ascii=False) + "\n")

    def stopping(self):
        return (self.directory / "stop.request").exists()

    def __enter__(self):
        self.event("started")
        return self

    def __exit__(self, kind, error, traceback):
        self.quit.set()
        self.thread.join()
        state = "stopped" if isinstance(error, (InterruptedError, KeyboardInterrupt)) or self.stopping() else "error" if error else "completed"
        self.update(state=state, error=str(error) if error else None)
        self.event(state, error=str(error) if error else None, snapshot=dict(self.state))


def statuses(root):
    result = []
    for path in sorted(Path(root).rglob("status.json")):
        try:
            item = read_json_snapshot(path)
            item["directory"] = str(path.parent)
            if item["state"] == "running":
                if not alive(item["pid"]):
                    item.update(state="error", error="Process disappeared; resume from last saved progress")
                elif time.time() - item["heartbeat"] > 20:
                    item["warning"] = "Heartbeat stale; process may be suspended or blocked"
            result.append(item)
        except (OSError, ValueError, KeyError):
            continue
    return result


class ProgressEstimates:
    """Smooth display rates over 30 seconds without modifying worker status files."""
    def __init__(self):
        self.samples = {}
        self.lock = threading.Lock()

    def enrich(self, items):
        with self.lock:
            for item in items:
                done, total = item.get("completed", 0), item.get("total", 0)
                percent = min(100.0, max(0.0, 100 * done / total)) if total > 0 else None
                item["progress_percent"] = percent
                key = (item["directory"], item.get("pid"), item.get("started_at"), item.get("phase"), item.get("unit"), total)
                samples = self.samples.setdefault(key, deque())
                stamp = item.get("heartbeat", 0)
                reset = bool(samples and (stamp - samples[-1][0] > 30 or done < samples[-1][1]))
                if reset:
                    samples.clear()
                if not samples or stamp > samples[-1][0]:
                    samples.append((stamp, done))
                while len(samples) > 2 and stamp - samples[1][0] >= 30:
                    samples.popleft()
                speed = None
                if len(samples) > 1 and stamp > samples[0][0]:
                    speed = (done - samples[0][1]) / (stamp - samples[0][0])
                elif not reset and item.get("phase") == "crc" and item.get("elapsed_seconds", 0) > 0:
                    speed = done / item["elapsed_seconds"]
                if item.get("state") != "running" or stamp < time.time() - 20:
                    speed = None
                item["display_speed"] = speed if speed is not None and math.isfinite(speed) and speed > 0 else None
                item["display_eta_seconds"] = max(0, total - done) / speed if item["display_speed"] and total > 0 else None
            active = {(i["directory"], i.get("pid"), i.get("started_at"), i.get("phase"), i.get("unit"), i.get("total", 0)) for i in items}
            self.samples = {key: value for key, value in self.samples.items() if key in active}
        return items


class EventHistory:
    """Incrementally read durable worker journals; never write to monitored processes."""
    def __init__(self):
        self.files = {}
        self.lock = threading.Lock()

    def read(self, root):
        records = []
        with self.lock:
            for path in sorted(Path(root).rglob("events.jsonl")):
                try:
                    size = path.stat().st_size
                    cached = self.files.get(str(path))
                    if cached is None or size < cached["offset"]:
                        cached = {"offset": 0, "started": None, "events": deque(maxlen=500)}
                        self.files[str(path)] = cached
                    metadata_path = path.parent / "status.json"
                    metadata = read_json_snapshot(metadata_path) if metadata_path.exists() else {}
                    with path.open("rb") as stream:
                        stream.seek(cached["offset"])
                        while line := stream.readline():
                            if not line.endswith(b"\n"):
                                break
                            cached["offset"] = stream.tell()
                            try:
                                event = json.loads(line)
                            except (ValueError, UnicodeError):
                                continue
                            if event.get("message") == "started":
                                cached["started"] = event["time"]
                            elif event.get("message") in ("completed", "error", "stopped"):
                                start = cached["started"]
                                cached["events"].append({"id": f"{path}:{event['time']}:{event['message']}",
                                    "state": event["message"], "finished_at": event["time"],
                                    "duration_seconds": max(0, event["time"] - start) if start is not None else None,
                                    "kind": metadata.get("kind", path.parent.name), "chunk": metadata.get("chunk"),
                                    "model": metadata.get("model"), "error": event.get("error"),
                                    "directory": str(path.parent), "started_at": start,
                                    "details": event.get("snapshot", dict(metadata) if start is not None
                                        and abs(metadata.get("started_at", -100) - start) < 1
                                        and metadata.get("state") == event["message"] else {
                                            "directory": str(path.parent), "error": event.get("error"), "journal": str(path)})})
                    records.extend(cached["events"])
                except (OSError, ValueError, KeyError):
                    continue
        # An abruptly killed worker cannot append its terminal event.
        for item in statuses(root):
            if item["state"] == "error" and item.get("error", "").startswith("Process disappeared"):
                started = item.get("started_at", item.get("heartbeat", 0))
                records.append({"id": f"{item['directory']}:{item.get('started_at')}:disappeared",
                    "state": "error", "finished_at": item.get("heartbeat", started),
                    "started_at": item.get("started_at"), "duration_seconds": item.get("elapsed_seconds"),
                    "kind": item.get("kind", "process"), "chunk": item.get("chunk"), "model": item.get("model"),
                    "directory": item["directory"], "error": item["error"], "details": item})
        visibility = Path(root) / "hidden_events.json"
        hidden = set(json.loads(visibility.read_text(encoding="utf-8")).get("ids", [])) if visibility.exists() else set()
        return sorted((r for r in records if r["id"] not in hidden),
                      key=lambda item: item["finished_at"], reverse=True)[:500]


PAGE = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SynthTab Monitor</title><style>
body{font:14px system-ui;margin:0;color:#192225;background:#f5f7f7}header{background:#fff;border-bottom:1px solid #ccd5d5;padding:20px 24px}
h1{font-size:22px;margin:0 0 6px}main{padding:20px 24px;overflow:auto}table{border-collapse:collapse;width:100%;min-width:1120px;table-layout:fixed;background:white}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}.sound-controls{display:flex;align-items:center;gap:16px;font-size:13px}label{display:flex;align-items:center;gap:8px}input{accent-color:#078777}button{font:inherit;cursor:pointer;padding:7px 10px;border:1px solid #ccd5d5;background:white;border-radius:4px}button:disabled{cursor:default;color:#8b9696}
h2{font-size:18px;margin:28px 0 12px}.history{min-width:740px}.history td{height:auto;font-size:13px}.history th:nth-child(1){width:180px}.history th:nth-child(3){width:120px}.history th:nth-child(4){width:140px}
.tabs{display:flex;gap:24px;border-bottom:1px solid #ccd5d5;margin-bottom:20px}.tabs button{border:0;border-radius:0;background:none;padding:12px 2px;border-bottom:3px solid transparent;color:#596668}.tabs button[aria-selected="true"]{border-bottom-color:#078777;color:#192225;font-weight:600}[hidden]{display:none!important}.history details{max-width:100%;margin-top:8px}.history pre{overflow-wrap:anywhere}
#toasts{position:fixed;right:20px;bottom:20px;width:min(380px,calc(100% - 40px));max-height:calc(100vh - 40px);overflow:auto;display:flex;flex-direction:column;gap:10px;z-index:10;pointer-events:none}.toast{position:relative;flex-shrink:0;overflow-wrap:anywhere;background:white;border:1px solid #ccd5d5;border-left:4px solid #078777;border-radius:6px;box-shadow:0 4px 20px #19222522;padding:16px 42px 16px 16px;pointer-events:auto}.toast.error{border-left-color:#bd2942}.toast.stopped{border-left-color:#835900}.toast strong{display:block;font-size:14px;color:#192225}.toast button{position:absolute;right:7px;top:7px;border:0;font-size:20px;padding:0;width:26px;height:26px;color:#596668}
th,td{text-align:left;padding:12px;border-bottom:1px solid #dce2e2;vertical-align:top;overflow-wrap:anywhere}th{background:#e8eded;font-size:12px}
.running{color:#06786b}.error{color:#bd2942}.completed{color:#32693c}.stopped{color:#835900}
progress{display:block;width:100%;height:9px;margin:10px 0;accent-color:#078777}small{display:block;color:#596668;line-height:1.5;margin-top:5px}
.primary{font-size:18px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.5}.path{height:42px;line-height:21px;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
details{margin-top:10px;font-size:12px}pre{white-space:pre-wrap;font:12px system-ui;margin:5px 0;max-width:100%}td{height:138px;box-sizing:border-box}summary{cursor:pointer;color:#596668}
@media(max-width:650px){main{padding:12px}header{padding:16px}th,td{padding:8px}table{min-width:840px}}
</style><header><div><h1>SynthTab · Монитор процессов</h1><small id="clock"></small></div><div class="sound-controls"><label><input type="checkbox" id="sound">Звуковые уведомления</label><button id="test-sound" disabled>Проверить звук</button></div></header>
<main><nav class="tabs" role="tablist" aria-label="Процессы"><button id="tab-active" role="tab" aria-selected="true" aria-controls="panel-active">Активные</button><button id="tab-history" role="tab" aria-selected="false" aria-controls="panel-history" tabindex="-1">История</button></nav>
<section id="panel-active" role="tabpanel" aria-labelledby="tab-active"><table><colgroup><col style="width:15%"><col style="width:11%"><col style="width:18%"><col style="width:17%"><col style="width:12%"><col style="width:27%"></colgroup><thead><tr><th>Процесс / этап</th><th>Состояние</th><th>Прогресс этапа</th><th>Осталось на этапе</th><th>Диск / GPU</th><th>Текущий файл / событие</th></tr></thead><tbody id="rows"></tbody></table><p id="empty"></p></section>
<section id="panel-history" role="tabpanel" aria-labelledby="tab-history" hidden><table class="history"><thead><tr><th>Завершено</th><th>Процесс / подробности</th><th>Результат</th><th>Длительность</th></tr></thead><tbody id="history"></tbody></table><p id="history-empty"></p></section></main><aside id="toasts" aria-live="polite" aria-label="Уведомления"></aside>
<script>
const fmt=n=>!Number.isFinite(n)?'—':Math.round(n).toLocaleString('ru');
const names={waiting:'Ожидание',running:'Работа',completed:'Завершено',error:'Ошибка',stopped:'Остановлено'};
const duration=n=>{if(!Number.isFinite(n))return 'Расчёт…';const minutes=Math.ceil(Math.max(0,n)/60);return minutes<1?'Меньше минуты':minutes<60?`Около ${minutes} мин`:`Около ${Math.floor(minutes/60)} ч ${minutes%60} мин`};
const quantity=(n,unit)=>unit==='bytes'?`${(n/2**30).toFixed(2)} ГиБ`:fmt(n);
const stages={crc:'1/2 · CRC архива и файлов',decode:'2/2 · FLAC и JAMS',training:'Обучение',validation:'Валидация',download:'Загрузка ZIP',sha1:'Проверка SHA-1 архива'};
function add(parent,text,tag='small',cls=''){const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;parent.append(e);return e}
const kindNames={verify:'Проверка целостности',prepare:'Подготовка данных',extract:'Распаковка',ingest:'Распаковка и проверка',review:'Разбор разметки',download:'Загрузка',training:'Обучение',queue:'Очередь',pilot:'Пилот',evaluation:'Оценка',evaluate:'Оценка'};
const exactDuration=n=>!Number.isFinite(n)?'—':`${Math.floor(n/3600)?Math.floor(n/3600)+' ч ':''}${Math.floor(n%3600/60)} мин ${Math.floor(n%60)} с`;
Object.assign(kindNames,{split_audit:'Проверка разделения данных',source_catalog:'Каталог и бюджет загрузки',pilot_wait:'Ожидание и запуск GPU-пилота'});
Object.assign(kindNames,{profile:'Диагностика производительности',profile_worker:'Замер модели'});
Object.assign(kindNames,{benchmark:'Сравнение ускорений',benchmark_worker:'Проверка варианта'});
const loaderNames={baseline:'LRU8',lru64:'LRU64',validated:'LRU64 с проверками по идентификаторам',batched:'Батчевое чтение по трекам',packed:'Упакованный mmap'};
Object.assign(stages,{benchmark:'Последовательная очередь',packing:'Упаковка mmap',packing_verified:'Упаковка проверена'});
Object.assign(stages,{data_only:'Загрузка 16 батчей без GPU',gpu_only:'16 GPU-шагов без загрузчика',full_profile:'64 полных шага',baseline:'Исходный загрузчик',lru64:'Кэш 64 треков',validated:'Повторное использование проверок',sequential:'Последовательный замер',parallel_pair_1:'Параллельная пара 1',parallel_pair_2:'Параллельная пара 2',optimized_pilot:'Пилот с выбранным загрузчиком'});
const finishedTime=n=>new Date(n*1000).toLocaleString('ru-RU',{timeZone:'Asia/Yekaterinburg'});
const eventTitle=e=>`${kindNames[e.kind]||e.kind}${e.model?' · '+e.model:''}${e.chunk?' · '+e.chunk:''}`;
function historySummary(parent,e){const s=e.details||{};
if(s.variant)add(parent,`${loaderNames[s.variant]||s.variant} · batch ${s.batch_size||'—'} · ${s.amp?'AMP FP16':'FP32'}`);
add(parent,`Начало: ${e.started_at?finishedTime(e.started_at):'не зафиксировано'}`);
add(parent,`Завершение: ${finishedTime(e.finished_at)} · Затрачено: ${exactDuration(e.duration_seconds)}`);
const outcomes={ingest:'Архив распакован, проверка целостности файлов и разметки завершена. Пригодность для обучения определяется отдельно по отчёту об отказах.',extract:'Файлы архива распакованы.',verify:'Проверка архива, распакованных файлов, аудио и разметки завершена. Непригодные аннотации перечислены в отдельном отчёте.',prepare:'Спектрограммы, разметка и список треков подготовлены.',review:'Причины отказов разобраны; найденные дубликаты записаны в отчёт.',download:'Архив скачан и проверен перед сохранением.'};
add(parent,e.state==='completed'?(outcomes[e.kind]||'Процесс успешно завершён.'):e.state==='stopped'?'Процесс остановлен. Продолжение требует повторного запуска.':'Процесс завершился с ошибкой; дальнейшие этапы не запущены.');
if(Number.isFinite(s.completed)&&Number.isFinite(s.total)){const units={stages:'этапов',tracks:'файлов',steps:'шагов'};add(parent,`Выполнено: ${quantity(s.completed,s.unit)} из ${quantity(s.total,s.unit)} ${units[s.unit]||''}`)}
if(Number.isFinite(s.free_disk_bytes))add(parent,`Свободное место при завершении: ${(s.free_disk_bytes/2**30).toFixed(1)} ГиБ`);
if(s.last_success)add(parent,`Последнее успешное действие: ${stages[s.last_success]||kindNames[s.last_success]||s.last_success}`);
add(parent,`Папка журналов: ${e.directory}`);
const technical=document.createElement('details');technical.dataset.technical='true';add(technical,'Технические данные (JSON)','summary');add(technical,JSON.stringify(s,null,2),'pre');parent.append(technical);
}
function selectTab(name,focus=false){for(const key of ['active','history']){const button=document.getElementById('tab-'+key),selected=key===name;button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;document.getElementById('panel-'+key).hidden=!selected;if(selected&&focus)button.focus()}try{localStorage.setItem('synthtab.tab',name)}catch(error){}}
for(const name of ['active','history']){const button=document.getElementById('tab-'+name);button.onclick=()=>selectTab(name);button.onkeydown=e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();selectTab(e.key==='Home'?'active':e.key==='End'?'history':name==='active'?'history':'active',true)}}}
try{selectTab(localStorage.getItem('synthtab.tab')==='history'?'history':'active')}catch(error){}
let audioContext=null;
function chime(state='completed'){if(!audioContext||audioContext.state!=='running'||!document.getElementById('sound').checked)return;const start=audioContext.currentTime;[state==='error'?440:660,state==='error'?330:880].forEach((frequency,i)=>{const tone=audioContext.createOscillator(),volume=audioContext.createGain();tone.type='sine';tone.frequency.value=frequency;volume.gain.setValueAtTime(0,start+i*.18);volume.gain.linearRampToValueAtTime(.08,start+i*.18+.025);volume.gain.exponentialRampToValueAtTime(.001,start+i*.18+.16);tone.connect(volume);volume.connect(audioContext.destination);tone.start(start+i*.18);tone.stop(start+i*.18+.18)})}
document.getElementById('sound').addEventListener('change',async e=>{const button=document.getElementById('test-sound');try{if(e.target.checked){audioContext=audioContext||new (window.AudioContext||window.webkitAudioContext)();await audioContext.resume();if(audioContext.state!=='running')throw Error('Аудио недоступно');chime()}button.disabled=!e.target.checked}catch(error){e.target.checked=false;button.disabled=true;document.getElementById('clock').textContent='Звук недоступен: '+error.message}});
document.getElementById('test-sound').addEventListener('click',()=>chime());
function toast(e){const host=document.getElementById('toasts'),box=document.createElement('section');box.className='toast '+e.state;add(box,`${names[e.state]}: ${eventTitle(e)}`,'strong');add(box,`Завершено ${finishedTime(e.finished_at)}`);add(box,`Длительность: ${exactDuration(e.duration_seconds)}`);if(e.error)add(box,e.error);const close=add(box,'×','button');close.setAttribute('aria-label','Закрыть уведомление');close.onclick=()=>box.remove();host.append(box);while(host.children.length>3)host.firstElementChild.remove();setTimeout(()=>box.remove(),20000)}
let seenEvents=null;
try{const stored=localStorage.getItem('synthtab.seen-events');if(stored)seenEvents=new Set(JSON.parse(stored))}catch(error){}
async function refreshHistory(){const response=await fetch('/api/history',{cache:'no-store'});if(!response.ok)throw Error(response.status);const events=await response.json(),body=document.getElementById('history');const expanded=new Set(Array.from(body.querySelectorAll('tr')).filter(r=>r.querySelector('details[open]')).map(r=>r.dataset.event));body.replaceChildren();document.getElementById('history-empty').textContent=events.length?'':'Завершённых процессов пока нет';
for(const e of events){const row=document.createElement('tr');row.dataset.event=e.id;[finishedTime(e.finished_at),eventTitle(e),names[e.state]||e.state,exactDuration(e.duration_seconds)].forEach((text,i)=>{const cell=add(row,text,'td',i===2?e.state:'');if(i===1){if(e.error)add(cell,e.error);const detail=document.createElement('details');detail.open=expanded.has(e.id);add(detail,'Подробности','summary');historySummary(detail,e);cell.append(detail)}});body.append(row)}
if(seenEvents===null){seenEvents=new Set(events.map(e=>e.id))}else{const fresh=events.filter(e=>!seenEvents.has(e.id)).reverse();fresh.slice(-3).forEach(toast);if(fresh.length)chime(fresh.some(e=>e.state==='error')?'error':'completed');events.forEach(e=>seenEvents.add(e.id))}
try{localStorage.setItem('synthtab.seen-events',JSON.stringify(Array.from(seenEvents).slice(-2000)))}catch(error){}
}
let refreshInFlight=false;
async function refresh(){if(refreshInFlight)return;refreshInFlight=true;try{const res=await fetch('/api/status',{cache:'no-store'});if(!res.ok)throw Error(res.status);const all=await res.json();const data=all.filter(s=>['running','waiting'].includes(s.state)).sort((a,b)=>(a.state==='running'?0:1)-(b.state==='running'?0:1)||(a.started_at||0)-(b.started_at||0)||a.directory.localeCompare(b.directory));
document.getElementById('clock').textContent=new Date().toLocaleString('ru');const rows=document.getElementById('rows');const expanded=new Set(Array.from(rows.querySelectorAll('tr')).filter(r=>r.querySelector('details[open]')).map(r=>r.dataset.directory));rows.replaceChildren();
document.getElementById('empty').textContent=data.length?'':'Нет запущенных процессов';
for(const s of data){const tr=document.createElement('tr');tr.dataset.directory=s.directory;const cells=Array.from({length:6},()=>document.createElement('td'));
add(cells[0],s.model||s.chunk||kindNames[s.kind]||s.kind,'div');add(cells[0],stages[s.phase]||kindNames[s.kind]||s.kind);
if(s.variant)add(cells[0],`${loaderNames[s.variant]||s.variant} · batch ${s.batch_size||'—'} · ${s.amp?'AMP FP16':'FP32'}`);
add(cells[1],names[s.state]||s.state,'div',s.state);add(cells[1],`PID ${s.pid}`);add(cells[1],`Прошло ${fmt(s.elapsed_seconds/60)} мин`);
add(cells[2],s.progress_percent==null?'—':`${s.progress_percent.toFixed(1)} %`,'div','primary');
const p=document.createElement('progress');p.max=100;p.value=s.progress_percent||0;cells[2].append(p);
add(cells[2],`${quantity(s.completed,s.unit)} / ${quantity(s.total,s.unit)}${s.unit==='tracks'?' файлов':s.unit==='steps'?' шагов':s.unit==='stages'?' этапов':s.unit==='frames'?' кадров':''}`);
if(s.kind==='verify'&&s.phase==='crc')add(cells[2],'Далее: декодирование и JAMS');
const eta=s.state==='completed'?'Завершено':s.state==='running'?duration(s.display_eta_seconds):'—';add(cells[3],eta,'div','primary');
add(cells[3],s.display_speed==null?'Скорость уточняется':s.unit==='bytes'?`${(s.display_speed/2**20).toFixed(1)} МиБ/с`:`${s.display_speed.toFixed(1)} ${s.unit==='tracks'?'файлов':s.unit==='frames'?'кадров':'шагов'}/с`);
add(cells[4],`${(s.free_disk_bytes/2**30).toFixed(1)} ГиБ свободно`,'div');add(cells[4],Number.isFinite(s.gpu_memory_bytes)?`GPU ${(s.gpu_memory_bytes/2**20).toFixed(0)} МиБ`:'GPU не используется');
const waitingLabel=s.kind==='pilot_wait'&&s.state==='waiting'?'Ожидает подготовки Peregrine и полной проверки Luthier':null;
const path=add(cells[5],s.error||s.warning||waitingLabel||s.current_file||s.last_success||'—','div','path');path.title=path.textContent;
const detail=document.createElement('details');detail.open=expanded.has(s.directory);add(detail,'Подробности','summary');add(detail,JSON.stringify({last_success:s.last_success,epoch:s.epoch,batch:s.batch,loss:s.loss,validation:s.validation,anchor:s.anchor_validation,validation_progress:s.validation_total?[s.validation_completed,s.validation_total]:undefined,checkpoint:s.last_checkpoint_at?new Date(s.last_checkpoint_at*1000).toLocaleString('ru'):undefined},null,2),'pre');cells[5].append(detail);
cells.forEach(c=>tr.append(c));rows.append(tr)}
await refreshHistory();
}catch(e){document.getElementById('clock').textContent='Ошибка связи: '+e.message}finally{refreshInFlight=false}}
refresh();setInterval(refresh,1000);
</script></html>'''


def dashboard_server(root, port=8765):
    root = external_path(root)
    estimates = ProgressEstimates()
    history = EventHistory()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/api/status", "/api/history"):
                self.send_error(404)
                return
            payload = history.read(root) if self.path == "/api/history" else estimates.enrich(statuses(root)) if self.path == "/api/status" else None
            data = PAGE.encode("utf-8") if self.path == "/" else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if self.path == "/" else "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_POST(self):
            self.send_error(405)
        def log_message(self, *args):
            pass
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(root, port=8765):
    with dashboard_server(root, port) as server:
        print(f"http://127.0.0.1:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve(args.root, args.port)
