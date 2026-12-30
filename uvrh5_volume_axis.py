import numpy as np
from scipy import ndimage
from itertools import combinations

VERSION='2026-12-08.5.1'
STABILITY_LEVELS=(.5,1.,1.5,2.)
AXIS_MODES=(('auto_10mm','자동 안정 10 mm — 0.5° → 1° → 1.5° → 2° → 전체'),
            ('stable_1deg','안정 10 mm — 1°'),('stable_1_5deg','안정 10 mm — 1.5°'),
            ('stable_2deg','안정 10 mm — 2°'),('all_slices','전체 중심곡선 장축'),
            ('image_z','원본 CT Z축 (K 방향)'))
AXIS_MODES = AXIS_MODES[:-1] + (('ulna_auto_10mm','척골 장축 · 자동 안정 10 mm — 0.5° 우선'),
               ('ulna_stable_1deg','척골 장축 · 안정 10 mm — 1°'),
               ('ulna_stable_1_5deg','척골 장축 · 안정 10 mm — 1.5°'),
               ('ulna_stable_2deg','척골 장축 · 안정 10 mm — 2°'),
               ('ulna_all_slices','척골 장축 · 전체 중심곡선')) + AXIS_MODES[-1:]
DEFAULTS=dict(volume_scan_axis=2,volume_fit_mode='auto_10mm',axis_window_mm=10.,
              axis_stability_deg=.5,axis_window_step_mm=None,ransac_threshold_mm=.35,ransac_trials=256,ransac_seed=20261207,
              ransac_pair_separation_mm=2.,reference_min_inlier_fraction=.5,
              window_min_inlier_fraction=.6,window_min_coverage_fraction=.8,window_min_native_centres=6,
              volume_max_axis_tilt_deg=80.,shaft_from_distal_mm=None,shaft_to_distal_mm=None,
              axis_CRP_RAS=None,axis_styloid_RAS=None)

def unit(v):
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n<1e-10: raise ValueError('Degenerate axis direction')
    return np.asarray(v,float)/n


def apply_affine(affine,ijk):
    return np.asarray(ijk)@np.asarray(affine)[:3,:3].T+np.asarray(affine)[:3,3]


def volume_centres(labels_ijk,affine,radius_label=1,scan_axis=2):
    labels=np.asarray(labels_ijk); affine=np.asarray(affine,float)
    if labels.ndim!=3 or affine.shape!=(4,4): raise ValueError('Expected 3D labels and 4x4 physical affine')
    xyz=np.nonzero(labels==radius_label)
    if not len(xyz[0]): raise ValueError('Radius label is empty')
    n=labels.shape[scan_axis]; counts=np.bincount(xyz[scan_axis],minlength=n)
    slices=np.flatnonzero(counts)
    ijk=np.column_stack([np.bincount(xyz[scan_axis],weights=xyz[j],minlength=n)[slices]/counts[slices] for j in range(3)])
    centres=apply_affine(affine,ijk)
    others=[i for i in range(3) if i!=scan_axis]
    pixel_area=float(np.linalg.norm(np.cross(affine[:3,others[0]],affine[:3,others[1]])))
    rows=[]
    for number,k in enumerate(slices):
        selectors=[slice(None)]*3; selectors[scan_axis]=int(k)
        mask=labels[tuple(selectors)]==radius_label
        positions=np.nonzero(mask)
        low=[p.min() for p in positions]; high=[p.max()+1 for p in positions]
        crop=mask[tuple(slice(a,b) for a,b in zip(low,high))]
        components,total=ndimage.label(crop,structure=np.ones((3,3),int))
        sizes=np.bincount(components.ravel())[1:]
        rows.append(dict(slice_index=int(k),centroid_ijk=ijk[number].tolist(),centroid_RAS=centres[number].tolist(),
                         voxel_count=int(counts[k]),area_mm2=float(counts[k]*pixel_area),
                         component_count=int(total),largest_component_fraction=float(sizes.max()/counts[k])))
    return rows


def ransac_line(centres,normal,distal_vector,settings=None,seed_offset=0):
    """3D orthogonal consensus; two-point hypotheses, NO SVD/PCA refit.

    Consensus refinement regresses all three physical coordinates on native
    plane position with the closed-form covariance/variance slope. The model
    and orthogonal-distance inlier tests remain explicit and reproducible.
    """
    cfg={**DEFAULTS,**(settings or {})}; c=np.asarray(centres,float); normal=unit(normal)
    if c.ndim!=2 or c.shape[1]!=3 or len(c)<3 or not np.isfinite(c).all(): raise ValueError('At least three finite centroids required')
    z=c@normal
    pairs=np.array(list(combinations(range(len(c)),2)),int)
    pairs=pairs[np.abs(z[pairs[:,1]]-z[pairs[:,0]])>=min(cfg['ransac_pair_separation_mm'],np.ptp(z)*.5)-1e-8]
    if not len(pairs): raise ValueError('No separated native-plane centres for RANSAC')
    rng=np.random.default_rng(int(cfg['ransac_seed'])+int(seed_offset))
    if len(pairs)>cfg['ransac_trials']: pairs=pairs[rng.choice(len(pairs),int(cfg['ransac_trials']),replace=False)]
    anchors=c[pairs[:,0]]; directions=c[pairs[:,1]]-anchors
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    delta=c[None,:,:]-anchors[:,None,:]
    squared=np.maximum(0.,np.sum(delta*delta,axis=2)-np.einsum('tnj,tj->tn',delta,directions)**2)
    masks=squared<=cfg['ransac_threshold_mm']**2+1e-12; counts=masks.sum(axis=1)
    spans=np.array([np.ptp(z[m]) if m.any() else 0. for m in masks])
    medians=np.array([np.median(squared[i,m]) for i,m in enumerate(masks)])
    best=int(np.lexsort((medians,-spans,-counts))[0]); mask=masks[best]
    if mask.sum()<2: raise ValueError('RANSAC consensus contains fewer than two centres')
    for _ in range(3):
        origin=c[mask].mean(axis=0); zz=z[mask]-z[mask].mean()
        denominator=float(zz@zz)
        if denominator<1e-12: raise ValueError('Consensus native-plane span is zero')
        a=unit(np.sum(zz[:,None]*(c[mask]-origin),axis=0)/denominator)
        if a@distal_vector<0: a=-a
        residual=c-origin; distances=np.linalg.norm(residual-np.outer(residual@a,a),axis=1)
        new=distances<=cfg['ransac_threshold_mm']+1e-8
        if np.array_equal(new,mask) or new.sum()<2: break
        mask=new
    # Refit once to the FINAL recorded consensus, so metadata and model agree.
    origin=c[mask].mean(axis=0); zz=z[mask]-z[mask].mean()
    a=unit(np.sum(zz[:,None]*(c[mask]-origin),axis=0)/(zz@zz))
    if a@distal_vector<0: a=-a
    residual=c-origin; distances=np.linalg.norm(residual-np.outer(residual@a,a),axis=1)
    denom=float(a@normal)
    if abs(denom)<1e-8: raise ValueError('Axis parallel to sampling planes')
    ends=origin+((z[[0,-1]]-origin@normal)/denom)[:,None]*a
    return dict(a=a.tolist(),origin=origin.tolist(),endpoints=ends.tolist(),
                inlier_mask=mask.tolist(),inlier_indices=np.flatnonzero(mask).tolist(),
                inlier_fraction=float(mask.mean()),inlier_span_mm=float(np.ptp(z[mask])),
                rms_mm=float(np.sqrt(np.mean(distances[mask]**2))),all_centres_rms_mm=float(np.sqrt(np.mean(distances**2))),
                residuals_mm=distances.tolist(),trials=len(pairs),seed=int(cfg['ransac_seed'])+int(seed_offset),
                threshold_mm=cfg['ransac_threshold_mm'],refinement='closed-form native-plane-coordinate linear regression on RANSAC consensus; no SVD/PCA')


def plane_frame(reference,landmarks,normal):
    a=unit(reference['a']); crp=np.asarray(landmarks['CRP_RAS'],float); styloid=np.asarray(landmarks['styloid_RAS'],float)
    transverse=styloid-crp; transverse-=a*(transverse@a)
    if np.linalg.norm(transverse)<1e-5: raise ValueError('CRP-to-styloid direction is degenerate')
    x=unit(transverse); y=unit(np.cross(a,x))
    return dict(x_coronal_RAS=x.tolist(),y_sagittal_RAS=y.tolist(),z_reference_RAS=a.tolist(),
                coronal_normal_RAS=y.tolist(),sagittal_normal_RAS=x.tolist(),landmarks=landmarks,
                definition='fixed coronal plane spans reference axis and CRP-to-radial-styloid vector; sagittal plane orthogonal; not scanner RAS XZ/YZ')


def projected_angles(a,frame):
    a=unit(a); z=np.asarray(frame['z_reference_RAS'])
    if a@z<0: a=-a
    return dict(coronal_deg=float(np.degrees(np.arctan2(a@frame['x_coronal_RAS'],a@z))),
                sagittal_deg=float(np.degrees(np.arctan2(a@frame['y_sagittal_RAS'],a@z))))


def anatomical_frame_candidates(radius_points,ulna_points,reference,settings=None):
    """Explicitly tentative volar/dorsal ulnar-corner midpoint; NEVER UV R."""
    cfg={**DEFAULTS,**(settings or {})}; v=np.asarray(radius_points); u=np.asarray(ulna_points)
    a=unit(reference['a']); q=v@a; uq=u@a
    distal=q>=q.max()-8.; rc=v[distal].mean(axis=0); uc=u[uq>=uq.max()-12.].mean(axis=0)
    toward=uc-rc; toward-=a*(toward@a); toward=unit(toward)
    ap=unit(np.cross(a,toward)); side=(v-rc)@toward; front=(v-rc)@ap
    rim=distal & (side>=np.quantile(side[distal],.65))
    corners=[]
    for keep in (front>=np.quantile(front[rim],.65),front<=np.quantile(front[rim],.35)):
        ids=np.flatnonzero(rim & keep); corners.append(v[ids[np.argmax(q[ids])]])
    radial=np.flatnonzero(distal & (side<=np.quantile(side[distal],.35)))
    styloid=v[radial[np.argmax(q[radial])]]; crp=np.mean(corners,axis=0)
    manual=cfg.get('axis_CRP_RAS') is not None and cfg.get('axis_styloid_RAS') is not None
    if manual: crp=np.asarray(cfg['axis_CRP_RAS'],float); styloid=np.asarray(cfg['axis_styloid_RAS'],float)
    return dict(CRP_RAS=crp.tolist(),styloid_RAS=styloid.tolist(),ulnar_corner_candidates_RAS=np.asarray(corners).tolist(),
                method='reviewer_positioned_CRP_and_styloid' if manual else 'tentative_midpoint_of_distal_ulnar_rim_corner_candidates_and_radial_sector_tip',
                manually_positioned=manual,anatomically_validated=False,
                warning='CRP is separate from UV R. Automatic corners/CRP/styloid are anatomical proposals and must be checked with the axis. Manual edits require re-search.')


def ten_mm_windows(c,normal,settings=None):
    """Exactly 10 physical native-plane mm; interpolated end centres explicit."""
    cfg={**DEFAULTS,**(settings or {})}; c=np.asarray(c); z=(c-c[0])@normal; length=cfg['axis_window_mm']
    step=cfg.get('axis_window_step_mm')
    if step is None: starts=z[z+length<=z[-1]+1e-6]
    else:
        if not 0<float(step)<=length: raise ValueError('Window search step must be >0 and <=10 mm')
        starts=np.arange(0.,max(-1e-6,float(z[-1]-length))+1e-6,float(step))
    result=[]
    for start in starts:
        end=float(start+length); ids=np.flatnonzero((z>=start-1e-6)&(z<=end+1e-6))
        interior=ids[(z[ids]>start+1e-6)&(z[ids]<end-1e-6)]
        endpoint=lambda level:np.array([np.interp(level,z,c[:,j]) for j in range(3)])
        samples=np.vstack([endpoint(start),c[interior],endpoint(end)])
        result.append(dict(start_mm=float(start),end_mm=end,native_indices=ids.tolist(),samples=samples,
                           interpolated_endpoints=[not np.any(np.isclose(z,start,atol=1e-6)),not np.any(np.isclose(z,end,atol=1e-6))]))
    return result


def within_both_planes(angles,threshold):
    return abs(float(angles['sagittal_deg']))<threshold and abs(float(angles['coronal_deg']))<threshold


def choose_window(profile,mode='auto_10mm'):
    """Threshold priority FIRST, then proximal-to-distal order within level."""
    mode='auto_10mm' if mode=='proximal_10mm' else mode  # old records migrate; never force a proximal interval
    fixed={'stable_1deg':1.,'stable_1_5deg':1.5,'stable_2deg':2.}
    if mode not in dict(AXIS_MODES): raise ValueError('Unknown axis selection mode: '+str(mode))
    counts={str(t):sum(within_both_planes(p['angles'],t) for p in profile) for t in STABILITY_LEVELS}
    levels=STABILITY_LEVELS if mode=='auto_10mm' else ((fixed[mode],) if mode in fixed else ())
    searched=[]
    for threshold in levels:
        hits=[i for i,p in enumerate(profile) if within_both_planes(p['angles'],threshold)]
        searched.append(dict(threshold_deg=threshold,count=len(hits)))
        if hits: return dict(index=hits[0],threshold_deg=threshold,counts=counts,searched=searched)
    return dict(index=None,threshold_deg=None,counts=counts,searched=searched)


def image_z_axis(rows,affine,carpal_centre,scan=2):
    """Explicit alternative: native image K direction, NOT a fitted bone axis.

    Keep the main axis-policy version unchanged: adding this optional method
    must not invalidate previously reviewed RANSAC cases.
    """
    c=np.asarray([r['centroid_RAS'] for r in rows],float); affine=np.asarray(affine,float); carpal=np.asarray(carpal_centre,float)
    a=unit(affine[:3,scan])
    # Judge the SIGN along K only. Euclidean distances to end centroids can
    # reverse a short radius when a tiny distal cap is shifted transversely.
    # Transverse displacement must not determine longitudinal polarity.
    direction_projection=float((carpal-c.mean(axis=0))@a)
    if direction_projection<0: a=-a
    if len(c)>1 and (c[-1]-c[0])@a<0: rows=rows[::-1]; c=c[::-1]
    others=[j for j in range(3) if j!=scan]; normal=unit(np.cross(affine[:3,others[0]],affine[:3,others[1]]))
    if normal@a<0: normal=-normal
    origin=c.mean(axis=0); levels=(c-origin)@normal; extent=float(np.ptp(levels)); denominator=float(a@normal)
    if abs(denominator)<1e-8: raise ValueError('Native image K direction is parallel to its I/J planes')
    display_extrapolated=extent<1e-8
    ends=np.vstack((origin-5.*a,origin+5.*a)) if display_extrapolated else origin+np.array([levels[0],levels[-1]])[:,None]/denominator*a
    warnings=['원본 CT Z축은 요골 해부학적 장축의 대체 투영 방향입니다. RANSAC 피팅이나 10 mm 안정성 판정을 수행하지 않습니다. 근위→원위 방향을 확인하십시오.']
    if abs(direction_projection)<=1.: warnings.append('K축 투영으로 근위/원위 방향 구분이 불확실합니다. CT와 축 표시를 직접 확인하십시오.')
    if extent<10.: warnings.append(f'요골 원본 K 방향 범위 {extent:.3f} mm < 10 mm입니다. Z축 대체 측정을 사용합니다.')
    if display_extrapolated: warnings.append('요골이 한 원본 단면에만 존재해 축 선을 표시용으로 10 mm 연장했습니다. 촬영 길이나 피팅 구간을 뜻하지 않습니다.')
    for r in rows: r['used_for_fit']=False
    return dict(status='provisional',method='native_CT_Z_axis',axis_version=VERSION,alternative_axis_version='2026-12-10.5.Z2',
                fit_mode='image_z',interval_selection='native_CT_Z_axis',selection_label='원본 CT Z축 (K 방향) — 보조 투영 측정',
                a=a.tolist(),origin=origin.tolist(),endpoints=ends.tolist(),centres=[],inlier_mask=[],inlier_indices=[],
                all_centres=c.tolist(),centroid_rows=rows,selected_row_indices=[],input_plane_count=len(rows),used_plane_count=0,
                interval_from_proximal_mm=[0.,extent],interval_from_distal_mm=[0.,extent],interval_is_fit_region=False,
                native_z_extent_mm=extent,shorter_than_10mm=extent<10.,display_extent_extrapolated=display_extrapolated,
                applied_threshold_deg=None,stable_found=False,stable_window_count=0,stable_window_counts={},threshold_search=[],window_profile=[],
                scan_axis=scan,native_plane_normal_RAS=normal.tolist(),native_plane_step_mm=float(abs(affine[:3,scan]@normal)),
                source_affine_RAS=affine.tolist(),source_label_value=1,axis_basis='normalized IJK-to-RAS K column, oriented proximal-to-distal; shared scene transform applied later',
                tilt_from_native_plane_normal_deg=float(np.degrees(np.arccos(np.clip(a@normal,-1,1)))),
                direction_distance_margin_mm=float(abs(direction_projection)),direction_projection_on_native_K_mm=direction_projection,
                direction_sign_rule='carpal-minus-radius-centroid projected onto native image K; transverse offsets ignored',warnings=warnings)


def estimate_axis(labels_ijk,affine,carpal_centre,radius_label=1,settings=None,radius_points=None,ulna_points=None,frame_landmarks=None,ulna_label=None,source_bone='radius'):
    requested=(settings or {}).get('volume_fit_mode','auto_10mm')
    if requested.startswith('ulna_'):
        if ulna_label is None: raise ValueError('척골 장축에는 명단/매니페스트에서 확인한 Ulna 라벨이 필요합니다.')
        cfg={**(settings or {}),'volume_fit_mode':requested.removeprefix('ulna_')}
        result=estimate_axis(labels_ijk,affine,carpal_centre,int(ulna_label),cfg,
                             radius_points,ulna_points,frame_landmarks,source_bone='ulna')
        result.update(fit_mode=requested,axis_reference_bone='ulna',source_label_value=int(ulna_label),
                      alternative_axis_version='2026-12-30.ulna.1',
                      axis_basis='Ulna native-plane centroids -> centre curve -> RANSAC; shared projection direction for UV and RH')
        result['selection_label']='척골 장축 · '+result['selection_label']
        result['warnings'].append('척골 기준 대안입니다. 요골 장축 기준 UV/RH와 기준 방향이 다를 수 있으므로 직접 검토하고 방법을 구분하십시오. 안정성의 시상/관상면은 기존 요골 CRP/경상돌기 후보로 정의합니다.')
        return result
    cfg={**DEFAULTS,**(settings or {})}; scan=int(cfg['volume_scan_axis']); rows=volume_centres(labels_ijk,affine,radius_label,scan)
    if cfg['volume_fit_mode']=='image_z':
        result=image_z_axis(rows,affine,carpal_centre,scan); result['source_label_value']=int(radius_label); return result
    if len(rows)<3: raise ValueError('Fewer than three radius-containing original planes')
    c=np.asarray([r['centroid_RAS'] for r in rows]); carpal=np.asarray(carpal_centre)
    n=min(4,max(1,len(rows)//8)); df=np.linalg.norm(c[:n].mean(axis=0)-carpal); dl=np.linalg.norm(c[-n:].mean(axis=0)-carpal)
    if source_bone=='ulna':
        # Use the image-plane projection for polarity; lateral styloid offsets
        # must not reverse the longitudinal direction of a short alternative.
        if (carpal-c.mean(axis=0))@unit(np.asarray(affine)[:3,scan])<0: rows=rows[::-1]; c=c[::-1]
    elif df<dl: rows=rows[::-1]; c=c[::-1]
    distal_vector=c[-n:].mean(axis=0)-c[:n].mean(axis=0)
    others=[j for j in range(3) if j!=scan]
    normal=unit(np.cross(np.asarray(affine)[:3,others[0]],np.asarray(affine)[:3,others[1]]))
    if normal@distal_vector<0: normal=-normal
    z=(c-c[0])@normal; extent=float(z[-1]); reference=ransac_line(c,normal,distal_vector,cfg)
    if frame_landmarks is None:
        if radius_points is None or ulna_points is None: raise ValueError('Actual radius/ulna mesh points or explicit anatomical frame landmarks required')
        frame_landmarks=anatomical_frame_candidates(radius_points,ulna_points,reference,cfg)
    frame=plane_frame(reference,frame_landmarks,normal); reference_good=reference['inlier_fraction']>=cfg['reference_min_inlier_fraction']
    windows=ten_mm_windows(c,normal,cfg); profile=[]
    for i,w in enumerate(windows):
        fit=ransac_line(w['samples'],normal,distal_vector,cfg,seed_offset=i+1); angles=projected_angles(fit['a'],frame)
        good=(len(w['native_indices'])>=cfg['window_min_native_centres'] and fit['inlier_fraction']>=cfg['window_min_inlier_fraction'] and
              fit['inlier_span_mm']>=cfg['axis_window_mm']*cfg['window_min_coverage_fraction']-1e-6)
        # The user-selected selection rule is ONLY the two angular tests.
        # Consensus quality is reported separately; it must not silently alter
        # the requested 0.5-degree definition of a qualifying window.
        stable=within_both_planes(angles,.5)
        item={k:v for k,v in w.items() if k!='samples'}
        item.update(fit=fit,angles=angles,consensus_quality_ok=bool(good),stable=bool(stable)); profile.append(item)
    mode='auto_10mm' if cfg['volume_fit_mode']=='proximal_10mm' else cfg['volume_fit_mode']
    choice=choose_window(profile,mode); threshold=choice['threshold_deg']; idx=choice['index']; warnings=[]
    counts=choice['counts']; manual=cfg.get('shaft_from_distal_mm') is not None and cfg.get('shaft_to_distal_mm') is not None
    short=extent<cfg['axis_window_mm']-1e-6
    if short:
        selected=reference; used=c; selected_rows=np.arange(len(c)); interval=[0.,extent]; selection='shorter_than_10mm_full_curve_preview'
        warnings.append(f'요골 원본 K 방향 길이 {extent:.3f} mm < 10 mm: 10 mm 구간을 만들 수 없습니다. 전체 RANSAC 축은 표시용입니다.')
    elif mode=='all_slices' or (idx is None and not manual):
        selected=reference; used=c; selected_rows=np.arange(len(c)); interval=[0.,extent]; selection='reviewer_selected_full_curve_RANSAC'
        if mode!='all_slices': selection='no_stable_window_full_curve_RANSAC'
    else:
        if manual:
            lo,hi=sorted([cfg['shaft_from_distal_mm'],cfg['shaft_to_distal_mm']]); target=extent-hi
            if abs((hi-lo)-cfg['axis_window_mm'])>1e-5: raise ValueError('Manual interval must be exactly 10 mm')
            idx=int(np.argmin([abs(p['start_mm']-target) for p in profile])); selection='manual_nearest_native_start_10mm'; threshold=None
        else: selection='first_proximal_to_distal_stable_10mm'
        selected=profile[idx]['fit']; used=windows[idx]['samples']; selected_rows=np.asarray(windows[idx]['native_indices'])
        interval=[profile[idx]['start_mm'],profile[idx]['end_mm']]
    stable_selected=selection=='first_proximal_to_distal_stable_10mm'
    selection_quality=selected['inlier_fraction']>=cfg['window_min_inlier_fraction'] and selected['inlier_span_mm']>=cfg['axis_window_mm']*cfg['window_min_coverage_fraction']-1e-6
    if selection=='no_stable_window_full_curve_RANSAC':
        checked='/'.join(f"{entry['threshold_deg']:g}°" for entry in choice['searched'])
        warnings.append(f'두 면 모두 {checked} 미만인 10 mm 구간 없음: 전체 중심곡선 RANSAC을 사용합니다.')
    if not reference_good: warnings.append('전체 중심선 RANSAC 기준축의 합의점 비율이 낮습니다. 안정성 판정을 확정하지 마십시오.')
    if stable_selected and not selection_quality: warnings.append('두 각도 조건은 충족하나 선택 창의 RANSAC 합의점 비율/범위가 부족합니다. 해부학적 장축을 직접 확인하십시오.')
    if abs(df-dl)<=1.: warnings.append('근위/원위 방향의 해부학적 구분이 불확실합니다.')
    warnings.append('시상·관상면은 CRP/경상돌기 후보로 정의합니다. 자동 CRP는 검증된 해부학적 정답이 아니며 UV의 R점과 다릅니다.')
    for i,r in enumerate(rows): r['used_for_fit']=bool(i in set(selected_rows.tolist()))
    a=np.asarray(selected['a']); tilt=float(np.degrees(np.arccos(np.clip(a@normal,-1,1))))
    if short: label='전체 중심곡선 RANSAC — 길이 10 mm 미만'
    elif stable_selected: label=f'안정 10 mm — 시상·관상 모두 {threshold:g}° 미만'
    elif manual and selection=='manual_nearest_native_start_10mm': label='수동 지정 10 mm RANSAC'
    elif mode=='all_slices': label='전체 중심곡선 RANSAC — 직접 선택'
    else: label='전체 중심곡선 RANSAC — 선택한 각도 기준의 구간 없음'
    bone_name='척골' if source_bone=='ulna' else '요골'
    warnings=[w.replace('요골 원본',bone_name+' 원본') for w in warnings]
    return dict(**selected,status='proposed' if stable_selected and selection_quality and reference_good else 'provisional',method='native_label_plane_centroids_RANSAC_10mm_stability',
                axis_reference_bone=source_bone,
                axis_version=VERSION,fit_mode=mode,interval_selection=selection,selection_label=label,
                applied_threshold_deg=threshold if stable_selected else None,
                stable_found=choice['index'] is not None,stable_window_count=counts[str(threshold)] if threshold is not None else 0,
                stable_window_counts=counts,threshold_search=choice['searched'],window_step_mm=cfg.get('axis_window_step_mm'),
                shorter_than_10mm=bool(short),native_z_extent_mm=extent,
                reference_consensus_quality_ok=bool(reference_good),selected_consensus_quality_ok=bool(selection_quality),
                centres=np.asarray(used).tolist(),all_centres=c.tolist(),centroid_rows=rows,selected_row_indices=selected_rows.tolist(),
                interval_from_proximal_mm=interval,interval_from_distal_mm=[extent-interval[1],extent-interval[0]],
                reference_fit=reference,stability_frame=frame,window_profile=profile,
                stability_criterion='each 10mm RANSAC axis compared with fixed whole-curve RANSAC reference; both sagittal AND coronal absolute differences strictly below the same threshold; auto threshold priority 0.5,1,1.5,2 degrees then whole curve; never per-point segment angles',
                scan_axis=scan,native_plane_normal_RAS=normal.tolist(),native_plane_step_mm=float(abs(np.asarray(affine)[:3,scan]@normal)),
                source_affine_RAS=np.asarray(affine).tolist(),source_label_value=int(radius_label),
                input_plane_count=len(rows),used_plane_count=len(selected_rows),tilt_from_native_plane_normal_deg=tilt,
                direction_distance_margin_mm=float(abs(df-dl)),warnings=warnings)

