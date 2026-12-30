"""Small analysis CSV and portable world-RAS Slicer Markups snapshots."""
import json,os
from pathlib import Path

COLS=['case_id','study_id','patient','side','position','condition','review_status','UV_mm','RH_mm',
      'U_RAS_x','U_RAS_y','U_RAS_z','R_RAS_x','R_RAS_y','R_RAS_z','S_RAS_x','S_RAS_y','S_RAS_z',
      'axis_RAS_x','axis_RAS_y','axis_RAS_z','axis_near_mm','axis_far_mm','axis_method']


def axis_method(axis):
    if axis.get('axis_reference_bone')=='ulna' or axis.get('fit_mode','').startswith('ulna_'):
        native=dict(axis,axis_reference_bone='radius',fit_mode=axis.get('fit_mode','').removeprefix('ulna_'))
        return 'ulna_'+axis_method(native)
    selected=axis.get('interval_selection','')
    if axis.get('fit_mode')=='image_z' or selected=='native_CT_Z_axis': return 'native_CT_Z_axis'
    if 'shorter_than_10mm' in selected: return 'full_sections_RANSAC_lt10mm'
    if selected=='first_proximal_to_distal_stable_10mm':
        threshold=axis.get('applied_threshold_deg')
        return f'stable_10mm_RANSAC_{threshold:g}deg' if threshold is not None else 'stable_10mm_RANSAC'
    if 'full_curve' in selected or axis.get('fit_mode')=='all_slices': return 'full_sections_RANSAC'
    if 'manual' in selected: return 'manual_10mm_RANSAC'
    if 'proximal_10mm' in selected: return 'proximal_first_10mm_RANSAC'
    return ''


def compact_row(case,record):
    record=record or {}; row={k:case.get(k,'') for k in COLS[:6]}
    row['review_status']=record.get('status','unreviewed')
    for k in ('UV_mm','RH_mm'): row[k]=record.get(k) if record.get('status')=='passed' else None
    for key in 'URS':
        point=record.get('world_points',{}).get(key)
        for j,d in enumerate('xyz'): row[f'{key}_RAS_{d}']=point[j] if point is not None else None
    vector=record.get('world_axis')
    for j,d in enumerate('xyz'): row[f'axis_RAS_{d}']=vector[j] if vector is not None else None
    axis=record.get('axis') or record.get('detection',{}).get('axis',{})
    interval=[] if axis.get('fit_mode')=='image_z' else axis.get('interval_from_distal_mm',[])
    row['axis_near_mm']=min(interval) if len(interval)==2 else None
    row['axis_far_mm']=max(interval) if len(interval)==2 else None
    row['axis_method']=axis_method(axis)
    if record.get('axis_migration_pending'): row['axis_method']='pending_axis_policy_update'
    return row


def markups_document(case,record):
    controls=[]
    for key in 'URS':
        p=record.get('world_points',{}).get(key)
        if p is None: continue
        controls.append(dict(id=str(len(controls)+1),label=key,description=f"{case['case_id']} | {'Ulna' if key=='U' else 'Radius'} | {record.get('status','edited')}",
                             associatedNodeID='',position=list(map(float,p)),orientation=[1,0,0,0,1,0,0,0,1],
                             selected=True,locked=False,visibility=True,positionStatus='defined'))
    return {'@schema':'https://raw.githubusercontent.com/Slicer/Slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json',
            'markups':[dict(type='Fiducial',coordinateSystem='RAS',coordinateUnits='mm',locked=False,
                            fixedNumberOfControlPoints=True,labelFormat='%N-%d',lastUsedControlPointNumber=len(controls),
                            controlPoints=controls,measurements=[],display=dict(visibility=True,opacity=1.,color=[0,0,0],selectedColor=[0,0,0],
                                                                              propertiesLabelVisibility=False,pointLabelsVisibility=True,textScale=1.8,glyphScale=2.))]}


def write_markups(folder,case,record):
    if not record.get('world_points'): return
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(case['case_id']+'_URS.mrk.json'); temp=dest.with_suffix('.json.tmp')
    temp.write_text(json.dumps(markups_document(case,record),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    os.replace(temp,dest)
