"""Validate compact review CSVs and restore their world-RAS measurements.

CSV is authoritative for the chosen round. SQLite retains richer geometry,
history and notes, but must not replace a newly supplied CSV with stale values.
"""
import copy
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from uvrh5_exports import COLS, compact_row


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numeric(row,key):
    value=row.get(key,'')
    if value is None or str(value).strip()=='': return None
    number=float(value)
    if not math.isfinite(number): raise ValueError('CSV에 유한하지 않은 수치: '+key)
    return number


def vector(row,prefix):
    values=[numeric(row,prefix+d) for d in 'xyz']
    if all(v is None for v in values): return None
    if any(v is None for v in values): raise ValueError('CSV의 3차원 좌표 일부가 누락됨: '+prefix)
    return values


def mode_from_method(method):
    method=str(method); prefix='ulna_' if method.startswith('ulna_') else ''
    native=method.removeprefix(prefix) if prefix else method
    if native=='native_CT_Z_axis': return 'image_z'
    if native.startswith('stable_10mm_RANSAC_'):
        threshold=float(native.removeprefix('stable_10mm_RANSAC_').removesuffix('deg'))
        mode={.5:'auto_10mm',1.:'stable_1deg',1.5:'stable_1_5deg',2.:'stable_2deg'}.get(threshold)
        if mode: return prefix+mode
    if native in ('full_sections_RANSAC','full_sections_RANSAC_lt10mm'): return prefix+'all_slices'
    if native=='manual_10mm_RANSAC': return prefix+'auto_10mm'
    if not native or native=='pending_axis_policy_update': return prefix+'auto_10mm'
    raise ValueError('CSV의 알 수 없는 장축 방식: '+method)


def read_snapshot(path,cases):
    lookup={c['case_id']:c for c in cases}; rows={}
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream); fields=reader.fieldnames or []
        if not set(COLS).issubset(fields): raise ValueError('선택한 CSV에 필수 열이 없습니다: '+str(path))
        for row in reader:
            key=row['case_id']
            if key not in lookup or key in rows: raise ValueError('CSV 사례 ID 중복/명단 불일치: '+key)
            case=lookup[key]
            for name in ('patient','side','position','condition'):
                if str(row[name])!=str(case[name]): raise ValueError(f'CSV {key}의 {name}이 매니페스트와 다릅니다.')
            norm=lambda x:str(x).strip().removesuffix('.0').lstrip('0')
            if norm(row['study_id'])!=norm(case['study_id']): raise ValueError('CSV 연구번호 불일치: '+key)
            status=row['review_status']
            if status not in ('passed','held','failed','edited','unreviewed','needs_axis_review'): raise ValueError('알 수 없는 CSV 판독 상태: '+status)
            points={k:vector(row,k+'_RAS_') for k in 'URS'}; axis=vector(row,'axis_RAS_')
            if axis is not None:
                if not np.isclose(np.linalg.norm(axis),1.,atol=1e-7): raise ValueError('CSV 장축이 단위벡터가 아닙니다: '+key)
                mode_from_method(row['axis_method'])
            if status=='passed':
                if axis is None or any(p is None for p in points.values()): raise ValueError('통과 CSV에 점/축 누락: '+key)
                expected=[np.dot(np.subtract(points['U'],points['R']),axis),np.dot(np.subtract(points['S'],points['U']),axis)]
                if any(numeric(row,k) is None for k in ('UV_mm','RH_mm')) or not np.allclose(expected,[numeric(row,k) for k in ('UV_mm','RH_mm')],atol=1e-6,rtol=0):
                    raise ValueError('CSV의 UV/RH가 저장 좌표·축과 일치하지 않습니다: '+key)
            elif any(numeric(row,k) is not None for k in ('UV_mm','RH_mm')):
                raise ValueError('통과하지 않은 CSV 행의 UV/RH는 빈칸이어야 합니다: '+key)
            rows[key]=row
    return fields,rows


def equal_row(first,second):
    numeric_keys=set(COLS[7:23])
    for key in COLS:
        a,b=first.get(key),second.get(key)
        if a is None: a=''
        if b is None: b=''
        if key in numeric_keys and a!='' and b!='':
            if not np.isclose(float(a),float(b),atol=1e-9,rtol=0): return False
        elif key=='study_id':
            if str(a).removesuffix('.0').lstrip('0')!=str(b).removesuffix('.0').lstrip('0'): return False
        elif str(a)!=str(b): return False
    return True


def overlay_record(case,record,row,path):
    if equal_row(compact_row(case,record),row): return record
    result=copy.deepcopy(record or {})
    result.update(case_id=case['case_id'],status=row['review_status'],
                  world_points={k:p for k in 'URS' if (p:=vector(row,k+'_RAS_')) is not None},
                  world_axis=vector(row,'axis_RAS_'),UV_mm=numeric(row,'UV_mm'),RH_mm=numeric(row,'RH_mm'),
                  csv_restore_row=dict(row),csv_restore_source=str(path))
    if not result.get('case_frame_to_world'): result['case_frame_to_world']=np.eye(4).tolist()
    if row['review_status']=='passed':
        result['confirmed']={k:True for k in ('U','R','S','axis')}; result['problems']={}
    elif row['review_status']=='unreviewed':
        result.update(confirmed={},problems={},detection={},axis={},selected_indices={},case_frame_to_world=np.eye(4).tolist())
    return result
