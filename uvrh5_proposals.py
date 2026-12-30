"""Inspectable anatomical ROI proposals, preserving tied heights and contact.

Every alternative remains max(projection along radial axis) INSIDE its stated
candidate anatomical region. Alternative ROIs are not verified anatomy.
No positive-gap, collision, unique-Z, UV-sign or RH-sign filter is applied.
"""
import numpy as np
import uvrh5_geometry as g

DEFAULTS={**g.DEFAULTS,'proposal_count':4,'minimum_candidate_separation_mm':0.05,
          'fallback_min_section_centres':3,'fallback_min_span_mm':3.0}


def review_axis(radius,carpal,settings):
    raise RuntimeError('v4 requires axis_override fitted by RANSAC from original volume plane centroids')


def add_option(bank,v,ids,a,title,method,quality='tentative',warnings=None):
    ids=np.asarray(ids,dtype=int)
    if not len(ids): return
    heights=v[ids]@a; top=heights.max()
    ties=ids[heights>=top-1e-7]
    # Equal Z never removes a point. Tied vertices are ordered deterministically
    # by distance to ROI centre; spatially distinct ties can be alternatives.
    centre=v[ids].mean(axis=0)
    ties=ties[np.argsort(np.linalg.norm(v[ties]-centre,axis=1),kind='stable')]
    for idx in ties:
        point=v[idx]
        if any(np.linalg.norm(point-np.asarray(o['point']))<1e-6 for o in bank): continue
        bank.append(dict(point=point.tolist(),vertex_id=int(idx),method=method,title=title,quality=quality,
                         warnings=list(warnings or []),roi_vertex_ids=ids.tolist(),
                         objective='maximum anatomical-axis projection inside the stated anatomical ROI',
                         height_tie_count=len(ties)))
        return


def complete_bank(bank,v,ids,a,title,count):
    """Use alternative anatomical subregions, not globally next-highest points."""
    ids=np.asarray(ids,dtype=int)
    if not len(ids): return bank
    x,y=g.basis(a); xy=np.column_stack((v[ids]@x,v[ids]@y))
    for j in range(2):
        for quantile in (.50,.35,.65,.20,.80,.10,.90):
            cutoff=np.quantile(xy[:,j],quantile)
            for mask in (xy[:,j]<=cutoff,xy[:,j]>=cutoff):
                subset=ids[mask]
                add_option(bank,v,subset,a,title+' · 구역 예비', 'anatomical_ROI_subregion_distal_maximum',
                           warnings=['해당 해부학적 후보영역의 다른 구역입니다. 전체 관절면의 옳은 최원위점인지 검토가 필요합니다.'])
                if len(bank)>=count: return bank[:count]
    # Disjoint transverse subregions ensure that a single sharp apex does not
    # make every reserve identical. These are still region maxima on the
    # original surface, with explicit unvalidated subregion provenance.
    for j in range(2):
        ordered=ids[np.argsort(xy[:,j],kind='stable')]
        for subset in np.array_split(ordered,count):
            add_option(bank,v,subset,a,title+' · 분할구역 예비','anatomical_ROI_partition_distal_maximum',
                       warnings=['후보 해부학적 영역을 나눈 구역의 최원위점입니다. 적절한 영역/관절면인지 확인하십시오.'])
            if len(bank)>=count: return bank[:count]
    # Tied plateaus are legitimate different XYZ points even with identical Z.
    for idx in ids[np.argsort(-(v[ids]@a),kind='stable')]:
        qmax=float((v[ids]@a).max())
        if float(v[idx]@a)<qmax-1e-7: break
        add_option(bank,v,[idx],a,title+' · 같은 높이 예비','anatomical_ROI_tied_surface_vertex')
        if len(bank)>=count: break
    return bank[:count]


def head_rois(radius,ulna,axis):
    a=np.asarray(axis['a']); origin=np.asarray(axis['origin']); v=g.points(ulna); rv=g.points(radius)
    q=(v-origin)@a; top=q.max(); sections=[]
    for h in np.arange(top-2.,top-16.,-1.):
        parts=g.section(ulna,origin+a*h,a)
        if parts:
            # The broad, round head cross section supplies a REGION cue only;
            # not an automatically accepted head/styloid classification.
            c=max(parts,key=lambda c:c['area']*(.5+.5*c['roundness']))
            sections.append((c['area'],c['centroid']))
    if sections:
        big=sorted(sections,key=lambda t:t[0],reverse=True)[:max(2,len(sections)//2)]
        centre=np.mean([c for _,c in big],axis=0); radius_hint=np.sqrt(np.median([ar for ar,_ in big])/np.pi)
    else:
        distal=v[q>=np.quantile(q,.75)]; centre=distal.mean(axis=0)
        lateral=distal-centre-np.outer((distal-centre)@a,a)
        radius_hint=max(1.,float(np.quantile(np.linalg.norm(lateral,axis=1),.6)))
    rc=rv[((rv-origin)@a)>((rv-origin)@a).max()-18].mean(axis=0)
    toward=rc-centre; toward-=a*(toward@a)
    toward=g.unit(toward) if np.linalg.norm(toward)>1e-7 else g.basis(a)[0]
    rois=[]
    for scale,shift in ((.65,0.),(.85,0.),(.75,.25),(.75,-.15)):
        cc=centre+toward*radius_hint*shift
        lateral=v-cc-np.outer((v-cc)@a,a)
        mask=(np.linalg.norm(lateral,axis=1)<=max(1.,scale*radius_hint)) & (q>=float((centre-origin)@a)-1.)
        ids=np.flatnonzero(mask)
        if len(ids): rois.append(ids)
    if not rois:
        lateral=v-centre-np.outer((v-centre)@a,a)
        score=np.linalg.norm(lateral,axis=1)
        ids=np.flatnonzero((q>=top-18.) & (score<=np.quantile(score[q>=top-18.],.6)))
        rois=[ids]
    return rois


def radial_regions(radius,ulna,axis):
    a=np.asarray(axis['a']); origin=np.asarray(axis['origin']); v=g.points(radius); u=g.points(ulna)
    q=(v-origin)@a; top=q.max(); distal=q>top-22.
    rc=v[distal].mean(axis=0); uq=(u-origin)@a; uc=u[uq>uq.max()-16.].mean(axis=0)
    toward=uc-rc; toward-=a*(toward@a)
    toward=g.unit(toward) if np.linalg.norm(toward)>1e-7 else g.basis(a)[0]
    lateral=(v-rc)@toward
    # The notch is on the ulnar side. The radial styloid is on the opposite
    # side. This does not use a radius-ulna nearest-point substitute.
    notch=[]; styloid=[]
    for quantile in (.65,.50,.80,.35):
        threshold=np.quantile(lateral[distal],quantile)
        notch.append(np.flatnonzero(distal & (lateral>=threshold)))
        styloid.append(np.flatnonzero(distal & (lateral<=np.quantile(lateral[distal],1-quantile))))
    return notch,styloid,toward,rc


def build_proposals(radius,ulna,carpal,settings=None,axis_override=None):
    cfg={**DEFAULTS,**(settings or {})}
    if axis_override is None: raise ValueError('Original-volume centroid axis required')
    axis=axis_override; a=np.asarray(axis['a'])
    v={'U':g.points(ulna),'R':g.points(radius),'S':g.points(radius)}
    banks={k:[] for k in 'URS'}; source={}
    for name,func in [('U',g.detect_u),('R',g.detect_r)]:
        try: source[name]=func(ulna,radius,axis,cfg) if name=='U' else func(radius,ulna,axis,cfg)
        except Exception as exc: source[name]=g.candidate(warnings=[f'Primary detector: {type(exc).__name__}: {exc}'])
        c=source[name]
        if c['point'] is not None:
            idx=int(np.argmin(np.linalg.norm(v[name]-c['point'],axis=1)))
            banks[name].append(dict(**c,title='기본 · '+('척골두 분리영역' if name=='U' else '절흔 추적영역'),
                                    vertex_id=idx,quality='primary_unvalidated',objective='anatomical ROI distal maximum'))
    urois=head_rois(radius,ulna,axis)
    for i,ids in enumerate(urois):
        add_option(banks['U'],v['U'],ids,a,f'척골두 중심영역 {i+1}','head_core_ROI_distal_maximum',
                   warnings=['분리 성분이 불명확해도 제시하는 척골두 추정영역입니다. 경상돌기/골편 오인을 확인하십시오.'])
    notch,styloid,toward,rc=radial_regions(radius,ulna,axis)
    alternatives=source['R'].get('details',{}).get('alternative_roi_vertex_ids',[])
    for i,ids in enumerate(alternatives):
        add_option(banks['R'],v['R'],ids,a,f'절흔 추적 예비영역 {i+1}','sigmoid_curvature_track_ROI_distal_maximum',warnings=['여러 절흔 후보 중 하나이며 수동 확인 전 미확정입니다.'])
    # When curvature is inconclusive, expose a low-confidence ulnar-facing wall
    # REGION instead of suppressing R. Its distal maximum is explicitly marked
    # tentative and must not be mistaken for confirmed sigmoid anatomy.
    normals=g.vtk.vtkPolyDataNormals(); normals.SetInputData(radius); normals.SplittingOff(); normals.ConsistencyOn(); normals.AutoOrientNormalsOn(); normals.Update()
    nn=g.vtk_to_numpy(normals.GetOutput().GetPointData().GetNormals()).astype(float)
    for i,ids in enumerate(notch):
        wall=ids[(nn[ids]@toward>.10) & (abs(nn[ids]@a)<.92)]
        if not len(wall): wall=ids
        add_option(banks['R'],v['R'],wall,a,f'절흔 위치 추정영역 {i+1}','ulnar_side_sigmoid_wall_ROI_distal_maximum',
                   warnings=['곡률로 절흔을 확정하지 못한 예비영역입니다. 월상골와 테두리/단순 척측 모서리인지 CT에서 확인하고 틀리면 실패로 저장하십시오.'])
    for i,ids in enumerate(styloid):
        add_option(banks['S'],v['S'],ids,a,f'요골 경상돌기 추정영역 {i+1}','radial_styloid_sector_ROI_distal_maximum',
                   warnings=['반대편 척골 위치를 이용해 제한한 요측 영역입니다. 실제 요골 경상돌기 끝인지 확인하십시오.'])
    rois={'U':urois[0],'R':notch[0],'S':styloid[0]}
    for k in 'URS':
        banks[k]=complete_bank(banks[k],v[k],rois[k],a,{'U':'척골두','R':'시상절흔','S':'요골 경상돌기'}[k],cfg['proposal_count'])
        for i,c in enumerate(banks[k]): c['option_index']=i
    return dict(version=g.VERSION,settings=cfg,axis=axis,options=banks,selected_indices={k:0 for k in 'URS'},
                candidates={k:banks[k][0] if banks[k] else g.candidate(warnings=['No valid surface vertices']) for k in 'URS'},
                strict_detector_diagnostics={k:{'method':c['method'],'warnings':c['warnings']} for k,c in source.items()},
                zero_policy='Equal axial heights, U=R/S=U coordinates across bones, mesh contact and 0 mm are retained')
