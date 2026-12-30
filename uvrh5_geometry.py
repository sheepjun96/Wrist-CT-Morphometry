"""Conservative UV/RH candidates on unchanged physical-mm triangle surfaces.

Anatomical detections are proposals and require manual review.
No UV/RH is calculated here while detecting candidates.
"""
import hashlib
import json
import math
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree, ConvexHull
from scipy.ndimage import gaussian_filter1d

VERSION = '2026-12-07.4'
DEFAULTS = dict(section_step_mm=1.0, end_margin_mm=2.0, shaft_min_span_mm=10.0,
                shaft_min_sections=7, shaft_max_area_cv=0.25, shaft_max_rms_mm=0.7,
                shaft_exclude_distal_mm=18.0, shaft_auto_max_fraction=0.60,
                shaft_from_distal_mm=None, shaft_to_distal_mm=None,
                ulna_section_step_mm=0.5, ulna_scan_depth_mm=20.0,
                component_min_area_mm2=0.35, component_min_slices=3,
                component_link_margin_mm=0.4, head_area_ratio=1.6,
                head_radial_advantage_mm=0.7, head_min_roundness=0.35,
                notch_scan_depth_mm=18.0, notch_contour_step_mm=0.5,
                notch_smoothing_sigma_mm=0.8, notch_min_hull_depth_mm=0.45,
                notch_facing_cos_min=0.65,
                notch_wall_normal_dot_min=0.45, notch_wall_axial_normal_max=0.85,
                notch_wall_support_mm=2.0,
                notch_min_concave_curvature_per_mm=0.02, notch_min_arc_mm=1.5,
                notch_min_slices=4, notch_min_span_mm=2.0,
                notch_mesh_capture_mm=0.9, point_surface_tolerance_mm=0.05)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-10:
        raise ValueError('Zero/nonfinite direction')
    return v / n


def basis(a):
    a = unit(a)
    v = np.eye(3)[np.argmin(np.abs(a))]
    x = unit(np.cross(a, v))
    return x, np.cross(a, x)


def points(poly):
    return vtk_to_numpy(poly.GetPoints().GetData()).astype(float)


def mesh_hash(poly):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(points(poly), dtype='<f8').tobytes())
    f = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    h.update(np.ascontiguousarray(f, dtype='<i8').tobytes())
    return h.hexdigest()


def read_mesh(path):
    r = vtk.vtkXMLPolyDataReader(); r.SetFileName(str(path)); r.Update()
    p = vtk.vtkPolyData(); p.DeepCopy(r.GetOutput())
    tag = p.GetFieldData().GetAbstractArray('SPACE')
    if not p.GetNumberOfPoints() or tag is None or tag.GetValue(0).upper() != 'RAS':
        raise ValueError('Expected nonempty explicitly tagged RAS VTP: ' + str(path))
    if p.GetNumberOfPolys() == 0:
        raise ValueError('Missing triangles')
    return p


def surface_distance(poly, p):
    loc = vtk.vtkStaticCellLocator(); loc.SetDataSet(poly); loc.BuildLocator()
    q = [0., 0., 0.]; cell = vtk.reference(0); sub = vtk.reference(0); d = vtk.reference(0.)
    loc.FindClosestPoint(p, q, cell, sub, d)
    return math.sqrt(max(0., float(d))), np.asarray(q)


def section(poly, origin, a):
    """Closed cutter contours, polygon area/centroid in physical millimetres.

    The outer loop is returned separately from any inner loops. Shaft selection
    rejects substantial competing outer components. No synthetic cut caps enter
    any point candidate or the actual measurement mesh.
    """
    x, y = basis(a)
    plane = vtk.vtkPlane(); plane.SetOrigin(origin); plane.SetNormal(a)
    cut = vtk.vtkCutter(); cut.SetInputData(poly); cut.SetCutFunction(plane); cut.Update()
    clean = vtk.vtkCleanPolyData(); clean.SetInputConnection(cut.GetOutputPort()); clean.Update()
    strip = vtk.vtkStripper(); strip.SetInputConnection(clean.GetOutputPort()); strip.JoinContiguousSegmentsOn(); strip.Update()
    data = strip.GetOutput()
    if not data.GetPoints():
        return []
    xyz = points(data); ids = vtk.vtkIdList(); data.GetLines().InitTraversal()
    result = []
    while data.GetLines().GetNextCell(ids):
        inds = [ids.GetId(i) for i in range(ids.GetNumberOfIds())]
        p = xyz[inds]
        if len(p) < 4 or np.linalg.norm(p[0] - p[-1]) > 1e-3:
            continue
        p = p[:-1]
        xy = np.column_stack(((p - origin) @ x, (p - origin) @ y))
        q = np.roll(xy, -1, axis=0)
        cross = xy[:, 0] * q[:, 1] - q[:, 0] * xy[:, 1]
        signed = cross.sum() / 2.
        if abs(signed) < 1e-6:
            continue
        centre = ((xy + q) * cross[:, None]).sum(axis=0) / (6 * signed)
        if signed < 0:
            xy, p = xy[::-1], p[::-1]
        perimeter = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum()
        result.append(dict(area=float(abs(signed)), centroid=np.asarray(origin) + centre[0]*x + centre[1]*y,
                           xyz=p, xy=xy, roundness=float(4*np.pi*abs(signed)/max(perimeter**2, 1e-9))))
    return sorted(result, key=lambda z: z['area'], reverse=True)


def contains(p, polygon):
    a = polygon; b = np.roll(a, -1, axis=0)
    crossing = ((a[:, 1] > p[1]) != (b[:, 1] > p[1]))
    at = (b[:, 0]-a[:, 0]) * (p[1]-a[:, 1]) / np.where(abs(b[:, 1]-a[:, 1])>1e-12, b[:, 1]-a[:, 1], 1e-12) + a[:, 0]
    return bool(np.count_nonzero(crossing & (p[0] < at)) % 2)


def fit_axis(radius, carpal_centre, settings=None):
    cfg = {**DEFAULTS, **(settings or {})}; v = points(radius)
    result = dict(status='needs_review', method='multiple_closed_section_area_centroids_TLS_two_passes',
                  centres=[], warnings=[], direction_source='labelled lunate centre; reviewer must confirm proximal-to-distal')
    centre = v.mean(axis=0)
    _, _, vv = np.linalg.svd(v-centre, full_matrices=False); a = vv[0]
    cue = np.asarray(carpal_centre, float) - centre
    alignment = float(np.dot(unit(cue), a))
    if abs(alignment) < 0.55:
        result['warnings'] = ['Cannot determine distal direction from labelled carpal anatomy']; return result
    if alignment < 0: a = -a
    result['direction_alignment'] = abs(alignment)
    for iteration in range(2):
        q = (v-centre) @ a; low, high = q.min(), q.max()
        interval = (cfg['shaft_from_distal_mm'], cfg['shaft_to_distal_mm'])
        if all(t is not None for t in interval):
            near, far = sorted(map(float, interval)); start, stop = high-far, high-near
        else:
            start = low + cfg['end_margin_mm']
            stop = min(low+(high-low)*cfg['shaft_auto_max_fraction'], high-cfg['shaft_exclude_distal_mm'])
        levels = np.arange(start, stop+1e-6, cfg['section_step_mm'])
        rows = []
        for level in levels:
            contours = section(radius, centre+a*level, a)
            if not contours: continue
            first = contours[0]
            # Inner marrow loops can occur; only disjoint substantial loops count.
            x,y = basis(a)
            competing = [c for c in contours[1:] if c['area'] > .15*first['area'] and
                         not contains(np.array([(c['centroid']-centre)@x,(c['centroid']-centre)@y]), first['xy'])]
            if competing: continue
            rows.append(dict(level=float(level), centre=first['centroid'], area=first['area']))
        if len(rows)<cfg['shaft_min_sections'] or rows[-1]['level']-rows[0]['level']<cfg['shaft_min_span_mm']:
            result['warnings']=['Insufficient included proximal shaft / closed sections; adjust interval or defer']; return result
        # Restrict automatic interval to the narrow stable proximal run.
        if interval[0] is None:
            kept=[]
            reference=np.median([r['area'] for r in rows[:max(3,len(rows)//3)]])
            for r in rows:
                if r['area']>1.4*reference: break
                kept.append(r)
            rows=kept
        if len(rows)<cfg['shaft_min_sections'] or rows[-1]['level']-rows[0]['level']<cfg['shaft_min_span_mm']:
            result['warnings']=['Metaphyseal expansion leaves insufficient shaft interval']; return result
        p=np.asarray([r['centre'] for r in rows]); origin=p.mean(axis=0)
        _,_,vv=np.linalg.svd(p-origin,full_matrices=False); fitted=vv[0]
        if fitted@a<0: fitted=-fitted
        delta=float(np.degrees(np.arccos(np.clip(fitted@a,-1,1))))
        a=fitted; centre=origin
    residual=(p-centre)-np.outer((p-centre)@a,a)
    rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
    cv=float(np.std([r['area'] for r in rows])/np.mean([r['area'] for r in rows]))
    high=float(((v-centre)@a).max()); projected=(p-centre)@a
    result.update(origin=centre.tolist(), a=a.tolist(), centres=p.tolist(), rms_mm=rms, area_cv=cv,
                  section_areas_mm2=[r['area'] for r in rows], iterations=2, final_iteration_angle_deg=delta,
                  interval_from_distal_mm=[float(high-projected.max()),float(high-projected.min())],
                  endpoints=[(centre+a*projected.min()).tolist(),(centre+a*projected.max()).tolist()],
                  warnings=['Proposed shaft interval MUST be confirmed proximal to old fracture and outside metaphysis'])
    good=rms<=cfg['shaft_max_rms_mm'] and cv<=cfg['shaft_max_area_cv'] and delta<10
    result['status']='proposed' if good else 'needs_review'
    if not good: result['warnings'].append('Unstable axis fit / area profile')
    return result


def induced_components(poly, selected):
    faces=vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1,4)[:,1:]
    edges=np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    good=selected[edges].all(axis=1); edges=edges[good]
    graph=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),
                     shape=(len(selected),len(selected))).tocsr()
    _,labels=connected_components(graph,directed=False)
    return [np.flatnonzero(selected & (labels==k)) for k in np.unique(labels[selected])]


def candidate(point=None, method='', warnings=None, roi=None, details=None):
    return dict(point=None if point is None else np.asarray(point,float).tolist(), method=method,
                warnings=list(warnings or []), roi_vertex_ids=list(map(int,roi)) if roi is not None else [], details=details or {})


def detect_u(ulna, radius, axis, cfg):
    a=unit(axis['a']); origin=np.asarray(axis['origin']); v=points(ulna); x,y=basis(a)
    top=float(((v-origin)@a).max()); previous=[]; roots={}; merges=[]; next_root=0; logs=[]
    for h in np.arange(top-cfg['ulna_section_step_mm']/2,top-cfg['ulna_scan_depth_mm'],-cfg['ulna_section_step_mm']):
        contours=[c for c in section(ulna,origin+a*h,a) if c['area']>=cfg['component_min_area_mm2']]
        current=[]
        for c in contours:
            linked=[]
            for old in previous:
                pc=np.array([(old['centroid']-origin)@x,(old['centroid']-origin)@y])
                cc=np.array([(c['centroid']-origin)@x,(c['centroid']-origin)@y])
                overlap=contains(pc,c['xy']) or contains(cc,old['xy'])
                if not overlap:
                    overlap=cKDTree(old['xy']).query(c['xy'])[0].min()<cfg['component_link_margin_mm']
                if overlap: linked.append(old)
            lineage=set().union(*(o['roots'] for o in linked)) if linked else {next_root}
            if not linked: roots[next_root]=[]; next_root+=1
            c['roots']=lineage; c['h']=float(h); current.append(c)
            if len(lineage)==1: roots[next(iter(lineage))].append(c)
            elif len(lineage)==2: merges.append((float(h),tuple(sorted(lineage))))
        logs.append(dict(height=float(h),components=[dict(area=c['area'],centroid=c['centroid'].tolist(),roots=sorted(c['roots'])) for c in current]))
        previous=current
    valid={k:r for k,r in roots.items() if len(r)>=cfg['component_min_slices']}
    details=dict(component_tracking=logs, persistent_roots=len(valid), transient_roots=len(roots)-len(valid))
    if len(valid)!=2 or not merges:
        return candidate(method='section_lineage_and_surface_cap',warnings=['Head/styloid components not separable, too short, or fragmented; no U assigned'],details=details)
    ks=list(valid); pair=tuple(sorted(ks)); merger=[h for h,r in merges if r==pair]
    if not merger: return candidate(method='section_lineage_and_surface_cap',warnings=['No continuous head/styloid merge identified'],details=details)
    radial=points(radius); radial_centre=radial[((radial-origin)@a)>((radial-origin)@a).max()-20].mean(axis=0)
    summary=[]
    for k in ks:
        rr=valid[k]; cc=np.mean([z['centroid'] for z in rr],axis=0)
        lateral=cc-radial_centre; lateral-=a*(lateral@a)
        summary.append(dict(root=k,area=float(np.median([z['area'] for z in rr])),distance=float(np.linalg.norm(lateral)),
                            roundness=float(np.median([z['roundness'] for z in rr])),top=max(z['h'] for z in rr)))
    head=max(summary,key=lambda z:z['area']); other=next(s for s in summary if s is not head)
    if (head['area']<cfg['head_area_ratio']*other['area'] or
        other['distance']-head['distance']<cfg['head_radial_advantage_mm'] or
        head['roundness']<cfg['head_min_roundness']):
        return candidate(method='section_lineage_and_surface_cap',warnings=['Area, radial-facing location and contour shape do not jointly distinguish head from styloid'],details=details)
    # Use the last separated section ABOVE the merge, rather than a plane
    # infinitesimally above the first merged sampled section.
    merge=max(merger); cap_level=merge+cfg['ulna_section_step_mm']+0.01
    selected=(v-origin)@a>cap_level
    components=[ids for ids in induced_components(ulna,selected) if len(ids)>=3]
    if len(components)<2:
        return candidate(method='section_lineage_and_surface_cap',warnings=['Original mesh cap does not form two unambiguous components'],details=details)
    scores=[]
    for root in (head['root'],other['root']):
        boundary=np.vstack([z['xyz'] for z in valid[root][:min(3,len(valid[root]))]])
        scores.append([float(cKDTree(v[ids]).query(boundary)[0].mean()) for ids in components])
    chosen=[int(np.argmin(s)) for s in scores]
    if chosen[0]==chosen[1] or any(min(s)>2.0 for s in scores):
        return candidate(method='section_lineage_and_surface_cap',warnings=['Tracked head/styloid contours do not map to distinct original surface caps'],details=details)
    ids=components[chosen[0]]
    point=v[ids[np.argmax(v[ids]@a)]]
    warnings=['Unvalidated anatomical proposal; confirm articular head, not styloid']
    if head['top']>other['top']: warnings.append('Short styloid or head appeared first in distal-to-proximal scan')
    if details['transient_roots']: warnings.append('Transient small components detected; inspect segmentation/fragments')
    details.update(root_summary=summary,merge_height_mm=merge,cap_level_mm=cap_level,cap_components=len(components),
                   cap_contour_matching_mean_mm=[min(s) for s in scores],selection='maximum axial projection of ORIGINAL mesh vertices in separated head cap')
    return candidate(point,'section_lineage_plus_radial_location_shape_and_mesh_cap',warnings,ids,details)


def uniform_contour(xy,step):
    q=np.vstack((xy,xy[0])); length=np.linalg.norm(np.diff(q,axis=0),axis=1); cum=np.r_[0,np.cumsum(length)]
    samples=np.arange(0,cum[-1],step)
    return np.column_stack([np.interp(samples,cum,q[:,j]) for j in (0,1)])


def detect_r(radius, ulna, axis, cfg):
    """Radial-facing sigmoid-wall proposal from cross-sectional concavity.

    Curvature = signed turning angle / contour arc step, unit mm^-1.
    Contours are smoothed ONLY for candidate recognition, never for measurement.
    This is NOT Teule's longitudinal mean-curvature algorithm or its threshold.
    """
    a=unit(axis['a']); origin=np.asarray(axis['origin']); x,y=basis(a); v=points(radius); u=points(ulna)
    high=float(((v-origin)@a).max()); uc=u[((u-origin)@a)>((u-origin)@a).max()-18].mean(axis=0)
    tracks=[]; ambiguous=0
    for h in np.arange(high-.5,high-cfg['notch_scan_depth_mm'],-cfg['section_step_mm']):
        contours=section(radius,origin+a*h,a)
        if not contours: continue
        c=contours[0]; xy=uniform_contour(c['xy'],cfg['notch_contour_step_mm'])
        if len(xy)<12: continue
        smooth=gaussian_filter1d(xy,cfg['notch_smoothing_sigma_mm']/cfg['notch_contour_step_mm'],axis=0,mode='wrap')
        e1=smooth-np.roll(smooth,1,axis=0); e2=np.roll(smooth,-1,axis=0)-smooth
        curvature=np.arctan2(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0],np.sum(e1*e2,axis=1))/cfg['notch_contour_step_mm']
        direction=np.array([(uc-c['centroid'])@x,(uc-c['centroid'])@y]); direction=unit(direction)
        centre=smooth.mean(axis=0); facing=(smooth-centre)@direction
        # Convex-hull deficit distinguishes an actual concave wall from a convex styloid edge.
        try: hull=ConvexHull(smooth)
        except Exception: continue
        hp=smooth[hull.vertices]; ha=hp; hb=np.roll(hp,-1,axis=0); edge=hb-ha
        t=np.clip(np.einsum('nmi,mi->nm',smooth[:,None,:]-ha[None,:,:],edge)/np.maximum((edge*edge).sum(axis=1),1e-12),0,1)
        depth=np.linalg.norm(smooth[:,None,:]-(ha[None,:,:]+t[:,:,None]*edge),axis=2).min(axis=1)
        # A sigmoid indentation may contain several negative-curvature runs.
        # First identify the connected hull-deficit REGION; then require
        # concave curvature within that region. Never substitute a global tip.
        ray_norm=np.linalg.norm(smooth-centre,axis=1)
        facing_cos=facing/np.maximum(ray_norm,1e-9)
        good=(facing_cos>=cfg['notch_facing_cos_min']) & (depth>=cfg['notch_min_hull_depth_mm'])
        # Circular runs; avoid treating two unrelated concavities as one notch.
        comps=[]; visited=set()
        for index in np.flatnonzero(good):
            if int(index) in visited: continue
            stack=[int(index)]; comp=[]
            while stack:
                k=stack.pop()
                if k in visited or not good[k]: continue
                visited.add(k); comp.append(k); stack.extend(((k-1)%len(good),(k+1)%len(good)))
            concave_fraction=float(np.mean(curvature[comp] < -cfg['notch_min_concave_curvature_per_mm'])) if comp else 0.
            if len(comp)*cfg['notch_contour_step_mm']>=cfg['notch_min_arc_mm'] and concave_fraction>=.25: comps.append(comp)
        # Track every anatomically facing indentation. A transient first dent
        # must not prevent identification of a later continuous sigmoid wall.
        attached=set()
        for comp in comps:
            zz=smooth[comp]; xyz=origin+a*h+zz[:,0,None]*x+zz[:,1,None]*y
            matches=[]
            for ti,track in enumerate(tracks):
                last=track[-1]
                gap=last['h']-h
                if ti in attached or gap<=0 or gap>2.1*cfg['section_step_mm']: continue
                lateral=(xyz.mean(axis=0)-last['xyz'].mean(axis=0))-a*(h-last['h'])
                if np.linalg.norm(lateral)<=3.: matches.append(ti)
            item=dict(h=float(h),xyz=xyz)
            if len(matches)==1:
                tracks[matches[0]].append(item); attached.add(matches[0])
            elif not matches:
                tracks.append([item]); attached.add(len(tracks)-1)
            else: ambiguous+=1
    eligible=[t for t in tracks if len(t)>=cfg['notch_min_slices'] and max(z['h'] for z in t)-min(z['h'] for z in t)>=cfg['notch_min_span_mm']]
    trace=eligible[0] if len(eligible)==1 else []
    wall_roi=None
    # Several curvature runs may be parts of the SAME sigmoid wall. Require
    # their support on one connected, ulnar-facing, non-distally-facing actual
    # surface patch; otherwise keep R undefined. Nearest-ulna distance is not
    # used as a substitute point or as the measurement criterion.
    if len(eligible)>1:
        normals=vtk.vtkPolyDataNormals(); normals.SetInputData(radius); normals.SplittingOff()
        normals.ConsistencyOn(); normals.AutoOrientNormalsOn(); normals.ComputePointNormalsOn(); normals.Update()
        nn=vtk_to_numpy(normals.GetOutput().GetPointData().GetNormals()).astype(float)
        direction=uc-v; direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-9)
        all_trace=[z for t in eligible for z in t]; q=(v-origin)@a
        lo=min(z['h'] for z in all_trace)-cfg['section_step_mm']
        hi=max(z['h'] for z in all_trace)+cfg['section_step_mm']+cfg['notch_mesh_capture_mm']
        wall=((nn*direction).sum(axis=1)>=cfg['notch_wall_normal_dot_min']) & (abs(nn@a)<=cfg['notch_wall_axial_normal_max']) & (q>=lo) & (q<=hi)
        qualified=[]
        for ids in induced_components(radius,wall):
            if len(ids)<8: continue
            tree=cKDTree(v[ids])
            supported=all(float(np.quantile(tree.query(np.vstack([r['xyz'] for r in t]))[0],.75))<=cfg['notch_wall_support_mm'] for t in eligible)
            if supported: qualified.append(ids)
        if len(qualified)==1:
            wall_roi=qualified[0]; trace=sorted(all_trace,key=lambda z:z['h'],reverse=True)
    details=dict(method='axial cross-section concavity toward ulna; NOT Teule software',curvature_unit='1/mm',
                 contour_sigma_mm=cfg['notch_smoothing_sigma_mm'], curvature_threshold_per_mm=cfg['notch_min_concave_curvature_per_mm'],
                 identified_sections=len(trace),persistent_indentation_tracks=len(eligible),ambiguous_sections=ambiguous)
    details['region_connection']='single connected original ulnar-facing sigmoid wall supports curvature tracks' if wall_roi is not None else 'single curvature track required / unresolved wall connectivity'
    details['alternative_roi_vertex_ids']=[np.flatnonzero(cKDTree(np.vstack([r['xyz'] for r in t])).query(v)[0]<=cfg['notch_mesh_capture_mm']).tolist() for t in eligible]
    if len(trace)<cfg['notch_min_slices'] or max([r['h'] for r in trace],default=0)-min([r['h'] for r in trace],default=0)<cfg['notch_min_span_mm'] or ambiguous>2:
        unresolved=np.vstack([r['xyz'] for t in eligible for r in t]) if eligible else None
        roi=np.flatnonzero(cKDTree(unresolved).query(v)[0]<=cfg['notch_mesh_capture_mm']) if unresolved is not None else None
        return candidate(method='sigmoid_concavity_trace',warnings=['Sigmoid notch region could not be identified with sufficient continuity; no R assigned'],roi=roi,details=details)
    samples=np.vstack([r['xyz'] for r in trace]); distance=cKDTree(samples).query(v)[0]
    ids=wall_roi if wall_roi is not None else np.flatnonzero(distance<=cfg['notch_mesh_capture_mm'])
    if len(ids)<3:
        return candidate(method='sigmoid_concavity_trace',warnings=['No adequate original-mesh sigmoid patch'],details=details)
    point=v[ids[np.argmax(v[ids]@a)]]
    details['selection']='distal boundary (maximum axial projection) of identified original-mesh sigmoid-wall patch'
    return candidate(point,'sigmoid_concavity_trace_original_mesh_distal_boundary',
                     ['Heuristic unvalidated notch/distal-rim proposal; CT confirmation REQUIRED'],ids,details)


def detect_candidates(radius, ulna, carpal_centre, settings=None):
    cfg={**DEFAULTS,**(settings or {})}; axis=fit_axis(radius,carpal_centre,cfg)
    result=dict(version=VERSION,settings=cfg,axis=axis,candidates={k:candidate(warnings=['Axis unavailable']) for k in 'URS'})
    if 'a' not in axis: return result
    a=np.asarray(axis['a']); v=points(radius)
    # The global distal radial point is explicitly only an initial styloid proposal.
    result['candidates']['S']=candidate(v[np.argmax(v@a)],'global_distal_radius_initial_styloid_proposal',
                                       ['Confirm radial styloid region; global distal maximum alone is not anatomical validation'])
    result['candidates']['U']=detect_u(ulna,radius,axis,cfg)
    result['candidates']['R']=detect_r(radius,ulna,axis,cfg)
    return result


def measure(U,R,S,a):
    U,R,S=(np.asarray(p,float) for p in (U,R,S)); a=unit(a)
    if any(p.shape!=(3,) or not np.isfinite(p).all() for p in (U,R,S)):
        raise ValueError('Three finite world-RAS points are required')
    return dict(UV_mm=float((U-R)@a),RH_mm=float((S-U)@a))


def projected_lines(U,R,S,a):
    a=unit(a); U,R,S=map(lambda p:np.asarray(p,float),(U,R,S))
    return dict(UV=[U.tolist(),(U+a*((R-U)@a)).tolist()],
                RH=[S.tolist(),(S+a*((U-S)@a)).tolist()])


def patch_polydata(poly, ids):
    selected=np.zeros(poly.GetNumberOfPoints(),bool); selected[np.asarray(ids,dtype=int)]=True
    faces=vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1,4)[:,1:]
    faces=faces[selected[faces].all(axis=1)]
    out=vtk.vtkPolyData(); out.SetPoints(poly.GetPoints())
    cells=vtk.vtkCellArray(); packed=np.column_stack((np.full(len(faces),3),faces)).astype(np.int64).ravel()
    cells.SetCells(len(faces),numpy_to_vtkIdTypeArray(packed,deep=True)); out.SetPolys(cells)
    return out
