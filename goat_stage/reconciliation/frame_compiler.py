"""Compile only uniquely determined frame targets, without repairing MIDI times.

Ambiguous note-off pairing is harmless ONLY when every note in its connected
component has the same GP string/fret: their active union is pairing-invariant.
No missing aligned event, guessed pitch position or conflicting target is allowed.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import io
import math

from goat_stage.annotations import AnnotationError, score_notes


def timed_events(payload):
    import mido
    midi=mido.MidiFile(file=io.BytesIO(payload))
    if midi.type==2:
        raise AnnotationError('asynchronous_midi')
    ticks, seconds, tempo = 0, Fraction(0), 500000
    events=[]
    for index,msg in enumerate(mido.merge_tracks(midi.tracks)):
        ticks+=msg.time
        seconds+=Fraction(msg.time*tempo,midi.ticks_per_beat*1000000)
        if msg.type=='set_tempo':
            if msg.tempo<=0:
                raise AnnotationError('invalid_tempo')
            tempo=msg.tempo
        if msg.type in ('note_on','note_off'):
            events.append(dict(id=index,pitch=msg.note,channel=msg.channel,
                               quarter=Fraction(ticks,midi.ticks_per_beat),time=seconds,
                               on=msg.type=='note_on' and msg.velocity>0))
    return events


def associate(score, quantized_events, aligned_events):
    owners=defaultdict(list)
    for n in score:
        owners[(n['pitch'],n['onset_q'])].append(n)
    if any(len(v)!=1 for v in owners.values()):
        raise AnnotationError('ambiguous_score_unison_ownership')
    q=[e for e in quantized_events if e['on']]
    a=[e for e in aligned_events if e['on']]
    if Counter((e['pitch'],e['quarter']) for e in q)!=Counter({k:1 for k in owners}):
        raise AnnotationError('score_quantized_events_differ')
    qp,ap=defaultdict(list),defaultdict(list)
    for e in q:
        qp[e['pitch']].append(e)
    for e in a:
        ap[e['pitch']].append(e)
    if {k:len(v) for k,v in qp.items()}!={k:len(v) for k,v in ap.items()}:
        raise AnnotationError('aligned_event_bijection_missing')
    assigned={}
    source_times=defaultdict(list)
    equivalent=0
    for pitch,original in qp.items():
        matches=ap[pitch]
        for qe,ae in zip(original,matches):
            owner=owners[(pitch,qe['quarter'])][0]
            assigned[ae['id']]=owner
            source_times[qe['quarter']].append(ae['time'])
        for left,right in zip(matches,matches[1:]):
            if left['time']==right['time']:
                lo,ro=assigned[left['id']],assigned[right['id']]
                if (lo['string'],lo['fret'])!=(ro['string'],ro['fret']):
                    raise AnnotationError('simultaneous_aligned_owners_differ')
                equivalent+=1
    # Check monotonic alignment across different score onsets, not within chords.
    groups=sorted(source_times.items())
    for (_,left),(_,right) in zip(groups,groups[1:]):
        if max(left)>min(right):
            raise AnnotationError('aligned_global_order_crossing')
    return assigned,equivalent


def invariant_components(events, assigned):
    active={}
    intervals=[]
    invariant_ambiguities=0
    for e in events:
        key=e['channel'],e['pitch']
        if e['on']:
            owner=assigned[e['id']]
            position=(owner['string'],owner['fret'])
            if key not in active:
                active[key]=dict(start=e['time'],count=0,positions=set(),ids=[],ambiguous=False)
            state=active[key]
            if state['count']:
                state['ambiguous']=True
            state['count']+=1
            state['positions'].add(position)
            state['ids'].append(e['id'])
        else:
            if key not in active:
                raise AnnotationError('orphan_midi_note_off')
            state=active[key]
            state['count']-=1
            if state['count']==0:
                if len(state['positions'])!=1:
                    raise AnnotationError('ambiguous_component_string_fret')
                if e['time']<=state['start']:
                    raise AnnotationError('nonpositive_midi_duration')
                string,fret=next(iter(state['positions']))
                intervals.append(dict(string=string,fret=fret,start=state['start'],end=e['time'],
                                      source_on_ids=state['ids'],pairing_invariant=state['ambiguous']))
                invariant_ambiguities+=int(state['ambiguous'])
                del active[key]
    if active:
        raise AnnotationError('unterminated_midi_notes')
    return intervals,invariant_ambiguities


def compile_frames(intervals, frame_count, hop=Fraction(2,125)):
    import numpy as np
    labels=np.full((frame_count,6),25,dtype=np.uint8)
    for n in intervals:
        if n['start']<0 or n['end']<=n['start']:
            raise AnnotationError('invalid_aligned_time')
        start=math.ceil(n['start']/hop)
        end=math.ceil(n['end']/hop)
        if end>frame_count:
            raise AnnotationError('aligned_notes_exceed_audio')
        s=n['string']-1
        if s not in range(6) or n['fret'] not in range(25):
            raise AnnotationError('unsupported_position')
        old=labels[start:end,s]
        if ((old!=25)&(old!=n['fret'])).any():
            raise AnnotationError('conflicting_frame_string_fret')
        labels[start:end,s]=n['fret']
    return labels


def compile_payloads(gp5,quantized,aligned,frame_count):
    score,tuning=score_notes(gp5)
    q,a=timed_events(quantized),timed_events(aligned)
    owners,coincident=associate(score,q,a)
    intervals,invariant=invariant_components(a,owners)
    labels=compile_frames(intervals,frame_count)
    serial=[dict(n,start=str(n['start']),end=str(n['end'])) for n in intervals]
    return labels,dict(tuning=tuning,score_notes=len(score),aligned_notes=len(owners),
                       coincident_same_position_pairs=coincident,
                       pairing_invariant_components=invariant,intervals=serial,
                       mapping_rule='Exact GP/quantized owners, equal per-pitch counts, globally monotonic source onset groups; pairing-invariant frame targets only')
