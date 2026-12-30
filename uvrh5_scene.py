"""3D Slicer review-only gate for 3D UV and ulnar-head-referenced RH.

Start from Slicer's Python console; see README.md. Actual measurement meshes
are displayed without smoothing. Candidates are locked, unvalidated proposals.
Held/failed cases reopen read-only in this review stage, without redetection.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
import uvrh5_geometry as g
from uvrh5_storage import Store

HOME=Path(__file__).resolve().parent
OWNER='UVRHReviewOwner'
COLORS={'U':(0.,.65,.58),'R':(1.,.48,0.),'S':(.15,.35,1.)}
REASONS={
 'U':['짧은 척골 경상돌기 또는 척골두가 먼저 나타남','경상돌기를 U로 오인','척골두·경상돌기 성분이 분리되지 않음','분할 오류·골편','기타'],
 'R':['잘못된 해부학적 위치 선택','후보 검출 실패','분할 오류','기타'],
 'S':['잘못된 해부학적 위치 선택','후보 검출 실패','분할 오류','기타'],
 'axis':['골간부 포함 범위 부족','골간단·부정유합부가 피팅에 포함됨','장축 방향 불확실','축 피팅 불안정','기타']}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def matrix_world(node):
    m=vtk.vtkMatrix4x4(); m.Identity()
    parent=node.GetParentTransformNode()
    if parent and not parent.GetMatrixTransformToWorld(m): raise ValueError('Nonlinear transform is not allowed for this physical-mm measurement')
    return np.array([[m.GetElement(i,j) for j in range(4)] for i in range(4)])


def world_polydata(node):
    import slicer
    transform=vtk.vtkGeneralTransform()
    slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(node.GetParentTransformNode(),None,transform)
    f=vtk.vtkTransformPolyDataFilter(); f.SetTransform(transform); f.SetInputData(node.GetPolyData()); f.Update()
    p=vtk.vtkPolyData(); p.DeepCopy(f.GetOutput()); return p


def point_world(node,index=0):
    p=[0.,0.,0.]; node.GetNthControlPointPositionWorld(index,p); return np.asarray(p)


class ReviewTool:
    def __init__(self,manifest=None,output=None,show=True,resume='last',auto_load=True,export_csv_path=None,measurement_round=None):
        import slicer,qt
        if not hasattr(slicer,'mrmlScene'): raise RuntimeError('Run inside 3D Slicer, not ordinary Python')
        self.slicer=slicer; self.qt=qt; self.token='uvrh-'+str(time.time_ns())
        self.manifest_path=Path(manifest or HOME/'input_manifest.json')
        self.manifest=json.loads(self.manifest_path.read_text(encoding='utf-8'))
        self.cases=self.manifest['cases']; ids=[c['case_id'] for c in self.cases]
        expected=int(self.manifest['audit'].get('expected_cases',len(ids)))
        if len(ids)!=expected or len(set(ids))!=expected: raise ValueError(f'Expected {expected} unique cases')
        self.measurement_round=measurement_round
        self.index=0; self.nodes=[]; self.observers=[]; self.models={}; self.markers={}; self.planes={}; self.patches={}
        self.settings=dict(g.DEFAULTS); self.busy=False; self.loading=False; self.closed=False
        self.store=Store(output or HOME/'results',self.cases,csv_path=export_csv_path); self.state=None; self.record=None; self.frame=None
        if measurement_round is not None: self.store.set_meta('measurement_round',int(measurement_round))
        self.load_errors=[]; self.last_error=None; self.geometry={}; self.distance_lines=[]
        self.previous_layout=slicer.app.layoutManager().layout if slicer.app.layoutManager() else None
        self.previous_background={}
        manager=slicer.app.layoutManager()
        if manager:
            for name in manager.sliceViewNames():
                composite=manager.sliceWidget(name).sliceLogic().GetSliceCompositeNode()
                self.previous_background[name]=(composite.GetBackgroundVolumeID(),composite.GetForegroundVolumeID(),composite.GetLabelVolumeID())
        self._build_ui(show)
        audit=dict(self.manifest['audit']); inaccessible=[]
        for c in self.cases:
            for p in [c.get('image_path'),c.get('label_path')]+list(c.get('mesh_paths',{}).values()):
                try:
                    if not p: raise OSError('Missing path')
                    with open(p,'rb') as f: f.read(16)
                except Exception as exc: inaccessible.append((c['case_id'],str(p),str(exc)))
        self.runtime_inaccessible=inaccessible
        self.audit_label.setText((f"{measurement_round}회 측정 · " if measurement_round else '')+f"사례 {len(ids)}/{expected} · 환자 {audit['patients']}명 · 중복 {len(ids)-len(set(ids))} · 준비단계 오류 {len(audit['missing_or_unreadable_cases'])} · 현재 열기 오류 {len(inaccessible)}\n"
                                 f"ID 출처: 명단 '{self.manifest['study_id_column']}' 열. 좌우/환측: 명단과 기존 CSV 대조. 메시: {audit['reused_mesh_cases']}건 기존 표면 재사용.")
        availability=HOME/'validation/candidate_availability.json'
        if availability.is_file():
            technical=json.loads(availability.read_text(encoding='utf-8'))
            if technical.get('geometry_code_sha256')==sha(Path(g.__file__)) and technical.get('case_count',expected)==expected:
                self.audit_label.setText(str(self.audit_label.text)+f"\n기본설정 자동 후보 완비: {technical['all_three_and_axis_proposed']}/{expected}건. 해부학적 정확도 검증 수치가 아닙니다. 미확정은 보류/실패로 남기십시오.")
        print('[UV/RH input audit]',json.dumps(audit,ensure_ascii=False), 'runtime inaccessible:',inaccessible)
        self.store.export()
        if resume=='last':
            last=self.store.meta('last_case_id')
            if last in ids: self.index=ids.index(last)
        elif resume=='unreviewed':
            self.index=next((i for i,c in enumerate(self.cases) if self.store.get(c['case_id']) is None),0)
        if auto_load: self.load(self.index)

    def _build_ui(self,show):
        q=self.qt; self.dock=q.QDockWidget('3D UV / RH — 후보 검토 및 승인',self.slicer.util.mainWindow())
        self.dock.setObjectName('UVRHReviewDock'); self.dock.setMinimumWidth(445)
        scroll=q.QScrollArea(); scroll.setWidgetResizable(True); body=q.QWidget(); layout=q.QVBoxLayout(body); scroll.setWidget(body); self.dock.setWidget(scroll)
        self.audit_label=q.QLabel(); self.audit_label.setWordWrap(True); layout.addWidget(self.audit_label)
        self.title=q.QLabel(); self.title.setWordWrap(True); self.title.setStyleSheet('font-weight:bold;font-size:14px'); layout.addWidget(self.title)
        self.status=q.QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        row=q.QHBoxLayout()
        for text,fn in [('이전',lambda:self.navigate(-1)),('다음',lambda:self.navigate(1)),('다음 미검토',self.next_unreviewed)]:
            b=q.QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        layout.addLayout(row)
        row=q.QHBoxLayout(); self.jump=q.QSpinBox(); self.jump.setRange(1,len(self.cases)); row.addWidget(self.jump)
        b=q.QPushButton('사례 번호로 이동'); b.clicked.connect(lambda:self.load(self.jump.value-1)); row.addWidget(b)
        self.filter=q.QCheckBox('검토 필요 사례만 이동'); row.addWidget(self.filter); layout.addLayout(row)
        form=q.QFormLayout(); self.reviewer=q.QLineEdit(str(self.store.meta('reviewer',''))); form.addRow('판독자',self.reviewer); layout.addLayout(form)
        group=q.QGroupBox('장축 피팅 — 관절면 원위 끝에서 근위 방향 거리(mm)'); f=q.QFormLayout(group)
        self.axis_auto=q.QCheckBox('가용 근위부의 좁고 안정된 구간 자동 제안'); self.axis_auto.setChecked(True); f.addRow(self.axis_auto)
        self.near=q.QDoubleSpinBox(); self.far=q.QDoubleSpinBox(); self.step=q.QDoubleSpinBox()
        for spin in (self.near,self.far): spin.setRange(0,300); spin.setDecimals(1)
        self.step.setRange(.3,5); self.step.setValue(self.settings['section_step_mm']); self.step.setSingleStep(.5)
        f.addRow('가까운 경계',self.near); f.addRow('먼 경계',self.far); f.addRow('단면 간격',self.step)
        self.refit=q.QPushButton('현재 사례 구간 재피팅 / 후보 다시 제안'); self.refit.clicked.connect(self.redetect); f.addRow(self.refit)
        layout.addWidget(group)
        row=q.QHBoxLayout(); self.focus_buttons={}
        for name in 'URS':
            b=q.QPushButton(name+' → CT 단면'); b.clicked.connect(lambda checked=False,k=name:self.focus(k)); self.focus_buttons[name]=b; row.addWidget(b)
        layout.addLayout(row)
        self.coordinates=q.QLabel(); self.coordinates.setWordWrap(True); self.coordinates.setTextInteractionFlags(q.Qt.TextSelectableByMouse); layout.addWidget(self.coordinates)
        row=q.QHBoxLayout(); self.roi_toggle=q.QCheckBox('U/R 후보 영역'); self.roi_toggle.setChecked(False); self.roi_toggle.toggled.connect(self.toggle_rois); row.addWidget(self.roi_toggle)
        self.centres_toggle=q.QCheckBox('단면 중심점'); self.centres_toggle.setChecked(True); self.centres_toggle.toggled.connect(self.toggle_centres); row.addWidget(self.centres_toggle)
        self.label_toggle=q.QCheckBox('원본 분할 단면'); self.label_toggle.toggled.connect(self.toggle_label); row.addWidget(self.label_toggle); layout.addLayout(row)
        self.details=q.QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(160); layout.addWidget(self.details)
        self.confirmations={}; group=q.QGroupBox('통과 전 직접 확인'); vv=q.QVBoxLayout(group)
        texts={'U':'U: 척골두 관절면 최원위점 (척골 경상돌기 제외)',
               'R':'R: sigmoid notch 원위 경계 (CT와 메시 확인)',
               'S':'S: 요골 경상돌기 끝',
               'axis':'장축: 골절보다 근위인 골간부 · 충분한 구간 · 근위→원위 방향',
               'CT':'원 CT·분할·메시 중첩과 실제 좌우/사례를 확인함'}
        for key,text in texts.items():
            check=q.QCheckBox(text); self.confirmations[key]=check; vv.addWidget(check)
        layout.addWidget(group)
        self.problem_widgets={}; group=q.QGroupBox('보류/실패 항목 — 복수 선택, 항목별 사유'); ff=q.QVBoxLayout(group)
        for key in ('U','R','S','axis'):
            row=q.QHBoxLayout(); check=q.QCheckBox('장축' if key=='axis' else key); combo=q.QComboBox(); combo.addItem('사유를 선택하세요'); combo.addItems(REASONS[key]); detail=q.QLineEdit(); detail.setPlaceholderText('기타 사유 / 항목별 상세')
            check.toggled.connect(lambda on,k=key:self.confirmations[k].setChecked(False) if on else None)
            row.addWidget(check); row.addWidget(combo); ff.addLayout(row); ff.addWidget(detail); self.problem_widgets[key]=(check,combo,detail)
        layout.addWidget(group)
        self.memo=q.QPlainTextEdit(); self.memo.setPlaceholderText('공통 메모'); self.memo.setMaximumHeight(80); layout.addWidget(self.memo)
        row=q.QHBoxLayout(); self.pass_button=q.QPushButton('통과 → 계산·저장'); self.pass_button.clicked.connect(lambda:self.save_clicked('passed')); row.addWidget(self.pass_button)
        for title,status in [('보류 저장','held'),('실패 저장','failed')]:
            b=q.QPushButton(title); b.clicked.connect(lambda checked=False,s=status:self.save_clicked(s)); row.addWidget(b)
        layout.addLayout(row)
        self.advance=q.QCheckBox('판정 저장 후 다음 미검토 사례'); self.advance.setChecked(True); layout.addWidget(self.advance)
        b=q.QPushButton('결과 CSV/XLSX 내보내기 재시도'); b.clicked.connect(self.retry_export); layout.addWidget(b)
        b=q.QPushButton('도구 종료 — 도구가 만든 노드만 제거'); b.clicked.connect(self.close); layout.addWidget(b)
        layout.addStretch(1)
        self.slicer.util.mainWindow().addDockWidget(q.Qt.RightDockWidgetArea,self.dock)
        self.dock.setVisible(bool(show))

    def own(self,node):
        node.SetAttribute(OWNER,self.token)
        if hasattr(node,'GetStorageNode') and node.GetStorageNode(): node.GetStorageNode().SetAttribute(OWNER,self.token)
        if hasattr(node,'GetNumberOfDisplayNodes'):
            for i in range(node.GetNumberOfDisplayNodes()):
                d=node.GetNthDisplayNode(i)
                if d: d.SetAttribute(OWNER,self.token)
        self.nodes.append(node); return node

    def clear_case(self):
        for node,tag in self.observers:
            try: node.RemoveObserver(tag)
            except Exception: pass
        self.observers=[]
        scene=self.slicer.mrmlScene
        owned=[scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes()) if scene.GetNthNode(i).GetAttribute(OWNER)==self.token]
        for node in owned:
            if node.GetScene()==scene: scene.RemoveNode(node)
        self.nodes=[]; self.models={}; self.markers={}; self.planes={}; self.patches={}; self.distance_lines=[]; self.frame=None

    def _model(self,poly,name,color,opacity=1.,parent=True):
        n=self.own(self.slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelNode',name)); n.SetAndObservePolyData(poly); n.CreateDefaultDisplayNodes(); self.own_display(n)
        d=n.GetDisplayNode(); d.SetColor(*color); d.SetOpacity(opacity); d.SetScalarVisibility(False); d.SetBackfaceCulling(False)
        if hasattr(d,'SetVisibility2D'): d.SetVisibility2D(True)
        else: d.SetSliceIntersectionVisibility(True)
        if parent and self.frame: n.SetAndObserveTransformNodeID(self.frame.GetID())
        return n

    def own_display(self,node):
        if node.GetDisplayNode(): node.GetDisplayNode().SetAttribute(OWNER,self.token)

    def _markup(self,class_name,name,coords,color,parent=True):
        n=self.own(self.slicer.mrmlScene.AddNewNodeByClass(class_name,name)); n.CreateDefaultDisplayNodes(); self.own_display(n)
        if parent and self.frame: n.SetAndObserveTransformNodeID(self.frame.GetID())
        for p in coords: n.AddControlPoint(vtk.vtkVector3d(*map(float,p)))
        n.SetLocked(True); d=n.GetDisplayNode(); d.SetSelectedColor(*color); d.SetColor(*color); d.SetTextScale(1.5); d.SetGlyphScale(1.7)
        return n

    def load(self,index,proposal=None):
        if self.busy or self.closed: return
        index=max(0,min(int(index),len(self.cases)-1)); self.loading=True; self.clear_case(); self.index=index
        self.case=self.cases[index]; self.jump.setValue(index+1); self.record=self.store.get(self.case['case_id']); self.load_errors=list(self.case.get('input_errors',[]))
        self.proposal_from_status=self.record['status'] if proposal is not None and self.record else None
        self.title.setText((f"{self.measurement_round}회 측정 · " if self.measurement_round else '')+f"{index+1}/{len(self.cases)} · 연구번호 {self.case['study_id']} ({self.case['patient']}) · {self.case['side']} · 자세 {self.case['position']} · {self.case['condition']}")
        self.status.setText('현재 사례만 불러오는 중…'); self.slicer.app.processEvents()
        for box in self.confirmations.values(): box.setChecked(False)
        for check,combo,detail in self.problem_widgets.values(): check.setChecked(False); combo.setCurrentIndex(0); detail.setText('')
        self.memo.setPlainText(''); self.state=None; self.geometry={}; self.label_node=None; self.ct_node=None; self.centres_node=None
        try:
            self.frame=self.own(self.slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode','UVRH case frame (shared rigid only)'))
            for name in ('radius','ulna'):
                path=self.case.get('mesh_paths',{}).get(name)
                if not path: raise ValueError('No actual measurement mesh: '+name)
                poly=g.read_mesh(path)
                if g.mesh_hash(poly)!=self.case['mesh_hashes'][name]: raise ValueError('Measurement mesh changed after input audit')
                self.geometry[name]=poly
                self.models[name]=self._model(poly,'UVRH actual measurement '+name,(.86,.86,.79) if name=='radius' else (.65,.72,.79),.85)
            if sha(self.case['label_path'])!=self.case['label_sha256']: raise ValueError('Segmentation changed: rerun prepare_uv_rh_inputs.py before review')
            if sha(self.case['image_path'])!=self.case['image_sha256']: raise ValueError('CT changed after input audit')
            self.ct_node=self.own(self.slicer.util.loadVolume(self.case['image_path']))
            self.ct_node.SetName('UVRH original CT'); self.ct_node.SetAndObserveTransformNodeID(self.frame.GetID())
            d=self.ct_node.GetDisplayNode(); d.AutoWindowLevelOff(); d.SetWindowLevel(1600,400)
            # The label volume is native data, not a smoothed segmentation representation.
            self.label_node=self.own(self.slicer.util.loadLabelVolume(self.case['label_path']))
            self.label_node.SetName('UVRH original labels'); self.label_node.SetAndObserveTransformNodeID(self.frame.GetID())
            self.slicer.app.layoutManager().setLayout(self.slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
            self.slicer.util.setSliceViewerLayers(background=self.ct_node,label=self.label_node if self.label_toggle.checked else None)
            if proposal is not None:
                self.state=proposal; self.record=None
            elif self.record and self.record.get('detection'):
                self.state=self.record['detection']
                if self.record.get('input_mesh_hashes')!=self.case['mesh_hashes']: self.load_errors.append('Saved review refers to different measurement meshes')
                if self.record.get('case_frame_to_world'):
                    m=vtk.vtkMatrix4x4()
                    for i in range(4):
                        for j in range(4): m.SetElement(i,j,self.record['case_frame_to_world'][i][j])
                    self.frame.SetMatrixTransformToParent(m)
            else:
                cache=self._cache_path(); fingerprint=self._fingerprint(self.settings)
                saved=json.loads(cache.read_text(encoding='utf-8')) if cache.is_file() else None
                if saved and saved.get('fingerprint')==fingerprint: self.state=saved['detection']
                else: self._detect()
            self.render_state()
            if self.record: self.restore_form(self.record)
            self.observers.append((self.frame,self.frame.AddObserver(self.slicer.vtkMRMLTransformNode.TransformModifiedEvent,self._frame_changed)))
            self.store.set_meta('last_case_id',self.case['case_id'])
        except Exception as exc:
            self.load_errors.append(f'{type(exc).__name__}: {exc}'); self.last_error=traceback.format_exc(); print(self.last_error)
            if self.state is None: self.state=dict(axis=dict(status='needs_review',warnings=self.load_errors),candidates={k:g.candidate(warnings=['Input load failed']) for k in 'URS'},settings=dict(self.settings))
        self.loading=False; self.update_status()
        self.focus_case_camera()
        if self.ct_node:
            self.slicer.util.resetSliceViews()
            if self.state['candidates']['R']['point'] is not None: self.focus('R')
        return self.state

    def focus_case_camera(self):
        if not self.models: return
        bounds=np.asarray([world_polydata(n).GetBounds() for n in self.models.values()])
        combined=[float(bounds[:,i].min() if i%2==0 else bounds[:,i].max()) for i in range(6)]
        manager=self.slicer.app.layoutManager()
        for i in range(manager.threeDViewCount):
            view=manager.threeDWidget(i).threeDView(); renderer=view.renderWindow().GetRenderers().GetFirstRenderer()
            renderer.ResetCamera(combined); renderer.ResetCameraClippingRange(combined); view.scheduleRender()

    def _fingerprint(self,settings):
        return dict(mesh_hashes=self.case.get('mesh_hashes'),settings=settings,geometry_code_sha256=sha(Path(g.__file__)),version=g.VERSION)

    def _cache_path(self):
        folder=self.store.folder/'case_cache'; folder.mkdir(exist_ok=True)
        return folder/(self.case['case_id']+'.json')

    def _detect(self):
        self.status.setText(' 장축 및 U/R/S 후보 탐지 중 — 아직 UV/RH를 계산하지 않습니다'); self.slicer.app.processEvents()
        self.state=g.detect_candidates(self.geometry['radius'],self.geometry['ulna'],self.case['carpal_centre_RAS'],self.settings)
        cache=self._cache_path(); temp=cache.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(fingerprint=self._fingerprint(self.settings),detection=self.state),ensure_ascii=False,allow_nan=False),encoding='utf-8'); os.replace(temp,cache)

    def redetect(self):
        if self.record and self.record['status'] in ('held','failed'):
            self.slicer.util.warningDisplay('보류/실패 사례는 이번 단계에서 재탐지·재측정하지 않습니다.'); return
        if not self.geometry or self.load_errors: return
        self.settings['section_step_mm']=float(self.step.value)
        if self.axis_auto.checked:
            self.settings['shaft_from_distal_mm']=None; self.settings['shaft_to_distal_mm']=None
        else:
            near,far=float(self.near.value),float(self.far.value)
            if far-near<self.settings['shaft_min_span_mm']:
                self.slicer.util.warningDisplay('피팅 구간은 최소 골간부 길이 이상이어야 합니다.'); return
            self.settings['shaft_from_distal_mm']=near; self.settings['shaft_to_distal_mm']=far
        self._detect(); proposed=self.state
        # Reload cached proposal to rebuild only this tool's case nodes.
        self.load(self.index,proposal=proposed)

    def render_state(self):
        axis=self.state.get('axis',{}); a=axis.get('a')
        if a:
            self.axis_node=self._markup('vtkMRMLMarkupsLineNode','UVRH +Z proximal → distal',axis['endpoints'],(.8,.1,.8))
            self.axis_node.SetNthControlPointLabel(0,'Proximal'); self.axis_node.SetNthControlPointLabel(1,'Distal (+Z)')
            self.axis_node.GetDisplayNode().SetPropertiesLabelVisibility(False)
            self.centres_node=self._markup('vtkMRMLMarkupsFiducialNode','UVRH shaft section centres',axis.get('centres',[]),(1.,.85,.1))
            self.centres_node.GetDisplayNode().SetPointLabelsVisibility(False)
            interval=axis.get('interval_from_distal_mm',[0,0]); self.near.setValue(interval[0]); self.far.setValue(interval[1])
        for name in 'URS':
            c=self.state['candidates'][name]
            if c['point'] is not None:
                n=self._markup('vtkMRMLMarkupsFiducialNode','UVRH '+name,[c['point']],COLORS[name]); n.SetNthControlPointLabel(0,name); self.markers[name]=n
            ids=c.get('roi_vertex_ids',[])
            if ids and name in ('U','R'):
                self.patches[name]=self._model(g.patch_polydata(self.geometry['ulna' if name=='U' else 'radius'],ids),'UVRH candidate patch '+name,COLORS[name],.55)
                self.patches[name].GetDisplayNode().SetVisibility(bool(self.roi_toggle.checked))
        self.refresh_overlays(); self.toggle_centres(self.centres_toggle.checked)

    def current_axis(self):
        if not hasattr(self,'axis_node') or self.axis_node.GetScene()!=self.slicer.mrmlScene: return None
        if self.axis_node.GetNumberOfControlPoints()!=2: return None
        try: return g.unit(point_world(self.axis_node,1)-point_world(self.axis_node,0))
        except ValueError: return None

    def current_points(self):
        return {k:point_world(n).tolist() for k,n in self.markers.items()
                if n.GetScene()==self.slicer.mrmlScene and n.GetNumberOfControlPoints()==1
                and n.GetNthControlPointPositionStatus(0)==self.slicer.vtkMRMLMarkupsNode.PositionDefined}

    def refresh_overlays(self):
        a=self.current_axis()
        if a is None: return
        x,y=g.basis(a)
        for name,p in self.current_points().items():
            p=np.asarray(p); plane=vtk.vtkPlaneSource(); half=27.
            plane.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
            plane.SetOrigin(p-half*x-half*y); plane.SetPoint1(p+half*x-half*y); plane.SetPoint2(p-half*x+half*y); plane.Update()
            if name in self.planes: self.planes[name].SetAndObservePolyData(plane.GetOutput())
            else: self.planes[name]=self._model(plane.GetOutput(),'UVRH plane '+name,COLORS[name],.17,parent=False)
        # Projection distance lines exist ONLY after a passed decision.
        passed=bool(self.record and self.record['status']=='passed')
        if passed and len(self.markers)==3:
            p=self.current_points(); lines=g.projected_lines(p['U'],p['R'],p['S'],a)
            if not self.distance_lines:
                for name,endpoints in lines.items():
                    node=self._markup('vtkMRMLMarkupsLineNode',f"{name} signed {self.record[name+'_mm']:+.4f} mm",endpoints,(1.,.1,.1) if name=='UV' else (.2,.45,1.),parent=False)
                    node.GetDisplayNode().SetPropertiesLabelVisibility(False); self.distance_lines.append(node)
            else:
                for node,endpoints in zip(self.distance_lines,lines.values()):
                    for j,p in enumerate(endpoints): node.SetNthControlPointPositionWorld(j,*p)

    def _frame_changed(self,*_):
        if not self.loading:
            self.refresh_overlays(); self.update_status()

    def focus(self,name):
        if name not in self.markers: return
        p=point_world(self.markers[name]); self.slicer.modules.markups.logic().JumpSlicesToLocation(*map(float,p),True)
        cross=self.slicer.mrmlScene.GetFirstNodeByClass('vtkMRMLCrosshairNode')
        if cross: cross.SetCrosshairRAS(*map(float,p))

    def toggle_rois(self,on):
        for n in self.patches.values(): n.GetDisplayNode().SetVisibility(bool(on))

    def toggle_centres(self,on):
        if self.centres_node: self.centres_node.GetDisplayNode().SetVisibility(bool(on))

    def toggle_label(self,on):
        if self.label_node:
            self.slicer.util.setSliceViewerLayers(label=self.label_node if on else None)

    def update_status(self):
        state=self.record['status'] if self.record else 'unreviewed'
        frozen=state in ('held','failed'); self.refit.setEnabled(not frozen and not self.load_errors)
        self.pass_button.setEnabled(not frozen and not self.load_errors and len(self.current_points())==3 and self.state.get('axis',{}).get('status')=='proposed')
        for spin in (self.axis_auto,self.near,self.far,self.step): spin.setEnabled(not frozen)
        self.status.setText('저장 상태: '+state+(' — 새 후보 미저장; SQLite의 이전 '+self.proposal_from_status+' 판정은 유지 중' if self.proposal_from_status else '')+(' — 보류/실패: 저장된 후보만 읽기, UV/RH 없음' if frozen else '')+
                            ('\nUV {:+.4f} mm · RH {:+.4f} mm'.format(self.record['UV_mm'],self.record['RH_mm']) if state=='passed' else '\n통과 전에는 UV/RH를 계산·표시하지 않습니다.')+
                            ('\nSQLite 저장 완료 / 내보내기 재시도 필요: '+self.store.export_error if self.store.export_error else ''))
        lines=[]
        current=self.current_points()
        for name in 'URS':
            exists=name in current; self.focus_buttons[name].setEnabled(exists)
            p=current.get(name)
            lines.append(f"{name}: "+(', '.join(f'{z:.3f}' for z in p)+' RAS mm' if exists else '미검출 — 점/평면 없음'))
        axis=self.state.get('axis',{}) if self.state else {}
        lines.append(f"장축 {axis.get('status')} · 중심점 {len(axis.get('centres',[]))} · RMS {axis.get('rms_mm','—')} mm")
        self.coordinates.setText('\n'.join(lines))
        details=list(self.load_errors)+self.case.get('input_warnings',[])+axis.get('warnings',[])
        for name,c in (self.state or {}).get('candidates',{}).items():
            details+=['['+name+' method] '+c.get('method','')]
            details+=['['+name+'] '+s for s in c.get('warnings',[])]
            if name=='R' and c.get('details',{}).get('curvature_unit'):
                details+=['[R curvature] signed axial-contour turning/arc length, unit 1/mm; detector-only contour smoothing, not Teule longitudinal mean curvature']
        self.details.setPlainText('\n'.join(details))

    def restore_form(self,record):
        self.memo.setPlainText(record.get('memo','')); self.reviewer.setText(record.get('reviewer',''))
        for k,v in record.get('confirmed',{}).items():
            if k in self.confirmations: self.confirmations[k].setChecked(bool(v))
        for k,v in record.get('problems',{}).items():
            if k in self.problem_widgets:
                check,combo,detail=self.problem_widgets[k]; check.setChecked(True)
                index=combo.findText(v['reason']); combo.setCurrentIndex(index if index>=0 else 0); detail.setText(v.get('detail',''))

    def _review_record(self):
        problems={}
        for k,(check,combo,detail) in self.problem_widgets.items():
            if check.checked:
                reason=str(combo.currentText) if combo.currentIndex>0 else ''
                problems[k]=dict(reason=reason,detail=str(detail.text).strip())
        transform_error=None
        try: frame=matrix_world(self.models['radius']) if 'radius' in self.models else np.eye(4)
        except Exception as exc: frame=None; transform_error=str(exc)
        record=dict(reviewer=str(self.reviewer.text).strip(),memo=str(self.memo.toPlainText()),problems=problems,
                    confirmed={k:bool(v.checked) for k,v in self.confirmations.items()},detection=self.state,
                    axis=self.state.get('axis',{}),world_points=self.current_points(),
                    world_axis=self.current_axis().tolist() if self.current_axis() is not None else None,
                    input_mesh_hashes=self.case.get('mesh_hashes',{}),input_label_sha256=self.case.get('label_sha256'),
                    input_paths=dict(CT=self.case.get('image_path'),label=self.case.get('label_path'),meshes=self.case.get('mesh_paths')),
                    case_frame_to_world=frame.tolist() if frame is not None else None,
                    transform_error=transform_error,version=g.VERSION,manifest_path=str(self.manifest_path),
                    computation_settings=self.state.get('settings',{}),
                    code_sha256={name:sha(HOME/name) for name in ('uvrh5_geometry.py','uvrh5_storage.py','uvrh5_scene.py')},
                    coordinate_policy='world RAS mm; shared rigid case frame only; RH=(S-U).a, UV=(U-R).a',
                    input_errors=self.load_errors)
        if frame is not None and self.state.get('axis',{}).get('centres'):
            cc=np.asarray(self.state['axis']['centres']); record['axis_centres_world_RAS']=(cc@frame[:3,:3].T+frame[:3,3]).tolist()
        return record

    def validate_pass(self,record):
        if self.load_errors: raise ValueError('Input errors block approval: '+ '; '.join(self.load_errors))
        if not record['reviewer']: raise ValueError('판독자 이름을 입력하세요')
        if self.record and self.record['status'] in ('held','failed'): raise ValueError('Deferred cases are read-only during this review stage')
        if len(record['world_points'])!=3 or record['world_axis'] is None: raise ValueError('U/R/S 또는 장축이 없습니다. 보류/실패 사유를 저장하세요.')
        if self.state['axis'].get('status')!='proposed': raise ValueError('불안정하거나 부족한 장축 피팅은 통과할 수 없습니다.')
        if record['case_frame_to_world'] is None: raise ValueError('Nonlinear/invalid parent transform cannot be approved')
        m=np.asarray(record['case_frame_to_world']); rot=m[:3,:3]
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rot),1.,atol=1e-6): raise ValueError('A common rigid transform is required; scaling/reflection not permitted')
        for node in list(self.models.values())+[self.ct_node,self.label_node,self.axis_node]+list(self.markers.values()):
            if node and not np.allclose(matrix_world(node),m,atol=1e-6): raise ValueError('CT, radius, ulna, points and axis do not share the same world transform')
        for name,p in record['world_points'].items():
            node=self.models['ulna' if name=='U' else 'radius']; poly=world_polydata(node)
            distance,_=g.surface_distance(poly,p)
            if distance>self.settings['point_surface_tolerance_mm']: raise ValueError(f'{name} is not on the actual world-RAS measurement mesh')
            proposed=np.asarray(self.state['candidates'][name]['point']); expected=rot@proposed+m[:3,3]
            if np.linalg.norm(np.asarray(p)-expected)>1e-4: raise ValueError('Candidate was manually moved; defer rather than remeasure in this review stage')
        expected_axis=rot@np.asarray(self.state['axis']['a'])
        if np.linalg.norm(record['world_axis']-expected_axis)>1e-5: raise ValueError('Axis was edited outside the section-fitting controls')
        record['world_mesh_hashes']={k:g.mesh_hash(world_polydata(n)) for k,n in self.models.items()}

    def save_decision(self,status,advance=False):
        record=self._review_record()
        if not record['reviewer']: raise ValueError('판독자 이름을 입력하세요')
        if status=='passed': self.validate_pass(record)
        self.record=self.store.save(self.case,record,status); self.proposal_from_status=None; self.store.set_meta('reviewer',record['reviewer'])
        if status!='passed':
            for n in self.distance_lines:
                if n.GetScene(): self.slicer.mrmlScene.RemoveNode(n)
            self.distance_lines=[]
        self.refresh_overlays(); self.update_status()
        if advance: self.next_unreviewed()
        return self.record

    def save_clicked(self,status):
        try:
            if self.record and self.record['status']=='passed' and status!='passed':
                if not self.slicer.util.confirmYesNoDisplay('기존 통과값을 현재 결과표에서 비우고 '+status+'로 변경합니까? 이력은 보존됩니다.'): return
            self.save_decision(status,bool(self.advance.checked))
        except Exception as exc:
            self.last_error=traceback.format_exc(); self.slicer.util.warningDisplay(str(exc))

    def needs_review(self,index):
        case=self.cases[index]; r=self.store.get(case['case_id'])
        return (not r or r['status']!='passed' or bool(case.get('input_errors')))

    def navigate(self,delta):
        for i in range(self.index+delta,len(self.cases) if delta>0 else -1,delta):
            if not self.filter.checked or self.needs_review(i): self.load(i); return

    def next_unreviewed(self):
        for step in range(1,len(self.cases)+1):
            i=(self.index+step)%len(self.cases)
            if self.store.get(self.cases[i]['case_id']) is None: self.load(i); return
        self.status.setText(f'{len(self.cases)}건 모두 판정되었습니다. 보류/실패 필터로 후속 대상을 확인하세요.')

    def retry_export(self):
        try: self.store.export(); self.update_status()
        except OSError as exc: self.store.export_error=str(exc); self.slicer.util.warningDisplay('SQLite 판정은 저장되어 있습니다. Excel/CSV를 닫고 재시도하세요.\n'+str(exc))

    def close(self):
        if self.closed: return
        self.clear_case(); self.store.close(); self.closed=True; self.dock.hide(); self.dock.deleteLater()
        manager=self.slicer.app.layoutManager()
        if manager and self.previous_layout is not None:
            manager.setLayout(self.previous_layout)
            for name,ids in self.previous_background.items():
                if manager.sliceWidget(name):
                    comp=manager.sliceWidget(name).sliceLogic().GetSliceCompositeNode()
                    for setter,nodeid in zip((comp.SetBackgroundVolumeID,comp.SetForegroundVolumeID,comp.SetLabelVolumeID),ids):
                        setter(nodeid if nodeid and self.slicer.mrmlScene.GetNodeByID(nodeid) else None)


_active=None


def start(manifest=None,output=None,resume='last',show=True):
    """Start/restart without clearing user nodes. Returns the review controller."""
    global _active
    if _active and not _active.closed: _active.close()
    _active=ReviewTool(manifest,output,show=show,resume=resume)
    return _active
