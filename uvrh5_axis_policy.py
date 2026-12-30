"""Preserve reviewed landmark positions across the December-8 axis policy."""
import copy,json
from datetime import datetime,timezone
from uvrh5_volume_axis import VERSION,DEFAULTS,AXIS_MODES


def normalize_settings(settings):
    cfg={**DEFAULTS,**(settings or {})}
    if cfg.get('volume_fit_mode') not in dict(AXIS_MODES): cfg['volume_fit_mode']='auto_10mm'
    # Old records cannot silently carry the removed fixed proximal interval.
    cfg['axis_window_step_mm']=None
    return cfg


def preserve_points(old,new):
    """Explicit manual points and previously reviewed selected candidates stay."""
    choices=dict(old.get('selected_indices',{})); edited=[]
    for key,bank in old.get('options',{}).items():
        for i,option in enumerate(bank):
            if i>=len(new['options'].get(key,[])): continue
            if option.get('manual_surface_edit') or option.get('preserved_reviewed_point') or choices.get(key)==i:
                preserved=copy.deepcopy(option); preserved['preserved_reviewed_point']=True
                new['options'][key][i]=preserved; edited.append((key,i))
    for key,index in choices.items():
        if index<len(new['options'].get(key,[])):
            new['selected_indices'][key]=index; new['candidates'][key]=new['options'][key][index]
    return edited


def migrate_reviews(db):
    """Transactionally invalidate only old axis decisions; retain ALL points."""
    stamp=datetime.now(timezone.utc).isoformat(); changed=0
    with db:
        for case_id,raw in db.execute('SELECT case_id,record FROM reviews').fetchall():
            record=json.loads(raw); axis=record.get('axis') or record.get('detection',{}).get('axis',{})
            if axis.get('axis_version')==VERSION or record.get('axis_migration_pending')==VERSION: continue
            db.execute('INSERT INTO events(case_id,time,status,record) VALUES(?,?,?,?)',(case_id,stamp,'axis_policy_20261208_archived',raw))
            record.update(status='needs_axis_review',UV_mm=None,RH_mm=None,confirmed={},axis_migration_pending=VERSION,
                          previous_axis_status=record.get('status'),previous_axis_reviewed_at=record.get('reviewed_at'))
            db.execute('UPDATE reviews SET status=?,UV=NULL,RH=NULL,record=? WHERE case_id=?',
                       ('needs_axis_review',json.dumps(record,ensure_ascii=False,allow_nan=False),case_id)); changed+=1
        db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('axis_policy_version',json.dumps(VERSION)))
    return changed
