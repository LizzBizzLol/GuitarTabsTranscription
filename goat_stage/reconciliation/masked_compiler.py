"""Conservative partially observed targets under Lisa's explicit mask amendment.

No timing is invented for a missing event: every possible GP source string for
that pitch is masked for the entire recording. Local ambiguity is masked only
when its exact support is bounded by the supplied aligned MIDI events.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
import math

from goat_stage.annotations import AnnotationError


def compile_masked(score,qevents,aevents,frame_count):
    import numpy as np
    if len(score['tracks'])!=1 or score['repeat_headers']:
        raise AnnotationError('unsupported_track_or_repeat_expansion')
    track=score['tracks'][0]
    if set(map(int,track['tuning']))!=set(range(1,7)) or track['percussion'] or score['unsupported_positions']:
        raise AnnotationError('unsupported_strings_or_frets')
    owners=defaultdict(list)
    for n in score['events']:
        if n['type']!='tie':
            owners[(n['pitch'],F(n['quarter']))].append(n)
    qons=[e for e in qevents if e['on']]
    aons=[e for e in aevents if e['on']]
    qgroups=defaultdict(list)
    for e in qons:
        qgroups[(e['pitch'],e['quarter'])].append(e)
    if Counter({k:len(v) for k,v in owners.items()})!=Counter({k:len(v) for k,v in qgroups.items()}):
        raise AnnotationError('score_quantized_expansion_not_proven')
    qp,ap=defaultdict(list),defaultdict(list)
    for e in qons: qp[e['pitch']].append(e)
    for e in aons: ap[e['pitch']].append(e)
    full_mask=set()
    reasons=[]
    assigned={}
    for pitch in qp.keys()|ap.keys():
        source=[n for (p,_),ns in owners.items() if p==pitch for n in ns]
        strings={n['string'] for n in source}
        q,a=qp[pitch],ap[pitch]
        if not source:
            # No source ownership means no safe affected-string localization.
            full_mask.update(range(1,7))
            reasons.append(dict(reason='aligned_pitch_without_GP_owner',pitch=pitch,scope='all_strings'))
            continue
        ambiguous_source=any(len(owners[(pitch,e['quarter'])])!=1 for e in q)
        # Without author event IDs, repeated equal pitches at different GP
        # positions must not acquire ownership from an assumed order alone.
        position_types={(n['string'],n['fret'],n['type']) for n in source}
        if len(q)!=len(a) or ambiguous_source or len(position_types)!=1:
            full_mask.update(strings)
            reasons.append(dict(reason='missing_extra_or_ambiguous_event_or_position',pitch=pitch,
                                strings=sorted(strings),quantized=len(q),aligned=len(a),scope='whole_recording'))
            continue
        for qe,ae in zip(q,a):
            assigned[ae['id']]=owners[(pitch,qe['quarter'])][0]
        tied=defaultdict(list)
        for ae in a: tied[ae['time']].append(assigned[ae['id']])
        for ns in tied.values():
            if len({(n['string'],n['fret'],n['type']) for n in ns})>1:
                full_mask.update(n['string'] for n in ns)
                reasons.append(dict(reason='coincident_different_owners',pitch=pitch,
                                    strings=sorted({n['string'] for n in ns}),scope='whole_recording'))
    labels=np.full((frame_count,6),25,dtype=np.uint8)
    mask=np.ones((frame_count,6),dtype=np.bool_)
    for s in full_mask: mask[:,s-1]=False
    active={}
    intervals=[]
    unknown=[]
    for e in aevents:
        key=e['channel'],e['pitch']
        if e['on']:
            if key not in active:
                active[key]=dict(start=e['time'],count=0,owners=[])
            active[key]['count']+=1
            active[key]['owners'].append(assigned.get(e['id']))
        else:
            if key not in active:
                raise AnnotationError('orphan_midi_note_off')
            state=active[key]
            state['count']-=1
            if state['count']==0:
                if e['time']<=state['start']:
                    raise AnnotationError('nonpositive_midi_duration')
                ns=state['owners']
                positions={(n['string'],n['fret']) for n in ns if n}
                supported=all(n and n['type']=='normal' and not any(x in n['effects'] for x in
                              ('grace','trill','tremoloPicking','harmonic')) for n in ns)
                if supported and len(positions)==1:
                    s,fret=next(iter(positions))
                    intervals.append(dict(start=state['start'],end=e['time'],string=s,fret=fret))
                else:
                    strings={n['string'] for n in ns if n}
                    if not strings:
                        strings=full_mask
                    unknown.append(dict(start=state['start'],end=e['time'],strings=sorted(strings)))
                del active[key]
    if active: raise AnnotationError('unterminated_midi_notes')
    hop=F(2,125)

    def bounds(n):
        if n['start']<0:
            raise AnnotationError('negative_aligned_time')
        start,end=math.ceil(n['start']/hop),math.ceil(n['end']/hop)
        if end>frame_count:
            raise AnnotationError('aligned_notes_exceed_audio')
        return start,end

    for n in intervals:
        start,end=bounds(n)
        s=n['string']-1
        old=labels[start:end,s]
        conflict=(old!=25)&(old!=n['fret'])
        mask[start:end,s]&=~conflict
        # Conflicting targets retain mask=False, regardless of later writes.
        labels[start:end,s]=n['fret']
    for n in unknown:
        start,end=bounds(n)
        for s in n['strings']: mask[start:end,s-1]=False
    # Unknown is a distinct sentinel, never the silence class (25).
    labels[~mask]=255
    valid=mask.sum(axis=0)
    known_active=((labels!=25)&mask).sum(axis=0)
    coverage=dict(total_string_frames=int(mask.size),verified_string_frames=int(mask.sum()),
                  verified_fraction=float(mask.mean()),per_string_verified=valid.tolist(),
                  per_string_active=known_active.tolist(),active_string_frames=int(known_active.sum()),
                  completely_masked_strings=sorted(full_mask),masked_local_components=len(unknown),
                  reasons=reasons)
    serial=[dict(n,start=str(n['start']),end=str(n['end'])) for n in intervals]
    return labels,mask,dict(coverage=coverage,intervals=serial,
                           assumption='Retained pitch events have exact GP/quantized ownership and a single GP string/fret/type across all possible source repeats; no ownership inferred from pitch alone, event rank, nearest time or interpolation.')
