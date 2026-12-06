"""Two new frozen best models on the already-exposed GuitarSet subset."""
from pathlib import Path

import numpy as np
import torch
from audio_utils import AudioConfig, atomic_json_save
from dataset import GuitarDataset
from dev_diagnostics import checkpoint_model
from guitarset_evaluation import (evaluate_variant, export_examples, fingerprint, fixed_examples,
                                 verified_sources, stop_check)
from experiment_runner import stage_logs
from packed_dataset import sha256
from process_monitor import Monitor, read_json_snapshot, require_space


def check_reference_manifest(prepared, reference):
    old = read_json_snapshot(reference/'identity.json')
    if sha256(prepared/'manifest.json') != old['manifest']:
        raise ValueError('GuitarSet prepared manifest differs from the frozen reference evaluation')


def evaluate_guitarset(config, training_folder, reports, signatures, parent):
    root = Path(config['root'])
    prepared = root/'guitarset'/'prepared_precision_v2'
    manifest = read_json_snapshot(prepared/'manifest.json')
    if (not manifest['complete'] or manifest['splits_assigned'] or len(manifest['records']) != 357 or
            manifest['total_frames'] != 680553 or len(manifest['rejected']) != 3):
        raise ValueError('Approved unsplit GuitarSet subset changed')
    reference = root/'guitarset'/'evaluations'/config['guitarset_reference']
    check_reference_manifest(prepared,reference)
    prior = read_json_snapshot(reference/'report.json')
    if not prior['complete'] or len(prior['variants']) != 8:
        raise ValueError('Completed reference external evaluation required')
    folder = root/'guitarset'/'evaluations'/('guitarset_'+training_folder.name)
    folder.mkdir(parents=True,exist_ok=True)
    records = sorted(manifest['records'],key=lambda r:str(r['annotation_path']))
    directory = parent.directory/training_folder.name/'guitarset_sources'
    with Monitor(directory,'guitarset_eval_check') as child,stage_logs(directory):
        own = child.stopping;child.stopping=lambda: parent.stopping() or own()
        hashes = verified_sources(root,manifest,child)
    variants = []
    for row in reports:
        path = training_folder/row['model']/'best_checkpoint.pt'
        variants.append(dict(id=row['model']+'_lr',model=row['model'],regime='LR=0.0003',
                             checkpoint=str(path),sha256=sha256(path),signatures=signatures,
                             dev_f1=row['best']['active_f1'],epoch=row['best_epoch']))
    draws_payload = read_json_snapshot(reference/'bootstrap_draws.json')
    groups = sorted({r['composition_id'] for r in records})
    if draws_payload['groups'] != groups or draws_payload['seed'] != 42:
        raise ValueError('GuitarSet bootstrap groups changed')
    draws = np.asarray(draws_payload['draws'],dtype=np.int64)
    expected = np.random.default_rng(42).integers(0,len(groups),size=(1000,len(groups)))
    if not np.array_equal(draws,expected):
        raise ValueError('Reference bootstrap draws changed')
    identity = dict(settings=dict(batch_size=256,precision='float32',context_frames=1,num_workers=0,seed=42),
                    manifest_sha256=sha256(prepared/'manifest.json'),sources=hashes,variants=variants,
                    reference_sha256=sha256(reference/'identity.json'),
                    fixed_sha256=sha256(reference/'fixed_examples.json'),draws_sha256=sha256(reference/'bootstrap_draws.json'),
                    code={n:sha256(Path(__file__).parent/n) for n in ('architecture_external.py','guitarset_evaluation.py',
                          'guitarset_evaluation_report.py','models.py','dataset.py','train_utils.py','dev_diagnostics.py','dev_audio_examples.py')})
    from dev_architecture_pilot import pin_identity
    pin_identity(folder/'identity.json',identity)
    atomic_json_save(draws_payload,folder/'bootstrap_draws.json')
    data = GuitarDataset([dict(audio_path=r['audio_path'],labels_path=r['labels_path'],group_id=r['group_id']) for r in records],
                         manifest['cache_dir'],context_frames=1,split=None,config=AudioConfig(**manifest['audio_config']),
                         lru_size=8,lru_bytes=2*2**30,reuse_validation=True)
    try:
        if len(data) != 680553:
            raise ValueError('GuitarSet frame coverage changed')
        for i,record in enumerate(data.records):
            payload = data._read_labels(record)
            if (payload.get('source_format') != 'guitarset_note_midi' or payload.get('tuning') != [40,45,50,55,59,64] or
                    payload.get('pitch_rounding') != 'floor(pitch+0.5)' or len(payload['labels']) != records[i]['frames']):
                raise ValueError('GuitarSet label grid/tuning mismatch')
        fixed = read_json_snapshot(reference/'fixed_examples.json')
        if fixed != fixed_examples(data,records):
            raise ValueError('GuitarSet fixed examples differ from reference')
        atomic_json_save(fixed,folder/'fixed_examples.json')
        results, cases = [], {}
        for i,variant in enumerate(variants):
            stop_check(parent)
            require_space(root,reserve_gib=config.get('reserve_gib',100))
            parent.update(total=2*680553,completed=i*680553,unit='frames',phase='External GuitarSet; frozen best',
                          model=variant['model'],queue_eta_seconds=None)
            directory = parent.directory/training_folder.name/('guitarset_'+variant['model'])
            with Monitor(directory,'guitarset_eval_model',model=variant['model'],chunk='LR=.0003 new architecture') as child,stage_logs(directory):
                own = child.stopping;child.stopping=lambda: parent.stopping() or own()
                model,state = checkpoint_model(variant['checkpoint'],variant['model'],signatures)
                if state['epoch'] != variant['epoch'] or state['history'][-1]['validation']['active_f1'] != variant['dev_f1']:
                    raise ValueError('Best checkpoint selection changed before external inference')
                if config['device']=='cuda':
                    torch.cuda.reset_peak_memory_stats()
                token = fingerprint(dict(evaluation=identity,variant=variant['id']))
                def progress(done):
                    parent.update(completed=i*680553+done,total=2*680553,unit='frames')
                target = folder/variant['id']
                result = evaluate_variant(model,data,records,target,token,child,groups,draws,device=config['device'],parent_update=progress)
                cases[variant['id']] = export_examples(model,data,records,fixed,result,target/'examples',token,child,config['device'])
                if sha256(variant['checkpoint']) != variant['sha256']:
                    raise ValueError('External evaluation changed checkpoint')
                model.cpu();del model,state
                if config['device']=='cuda':
                    torch.cuda.empty_cache()
            results.append(dict(variant=variant,metrics=result))
            atomic_json_save(dict(complete=False,variants=results),folder/'report.json')
        data.assert_unchanged()
        for path,expected_hash in hashes.items():
            stop_check(parent)
            if sha256(path) != expected_hash:
                raise ValueError('GuitarSet source changed during evaluation')
        result = dict(complete=True,variants=results,frames=680553,tracks=357,quarantined=3,
                      fixed_examples=fixed,test_used=False,training=False,guitarset_exposed=True,
                      reference=config['guitarset_reference'],checkpoints_unchanged=True)
        atomic_json_save(result,folder/'report.json')
        links = ['<!doctype html><meta charset="utf-8"><title>New architecture GuitarSet examples</title>',
                 '<h1>Frozen models: GuitarSet examples</h1>']
        links += [f'<p><a href="{v["id"]}/examples/listen.html">{v["model"]}</a></p>' for v in variants]
        (folder/'listen.html').write_text('\n'.join(links),encoding='utf-8')
        return folder
    finally:
        data._lru.clear()
