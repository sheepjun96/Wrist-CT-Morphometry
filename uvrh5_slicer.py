"""Simplified Slicer reviewer: basic + three reserves, one save-and-next action."""
import hashlib,json,sqlite3,sys,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import vtk
import uvrh5_geometry as g
import uvrh5_proposals as proposals
import uvrh5_scene as scene
import uvrh5_volume_axis as volume_axis
from uvrh5_csv_restore import mode_from_method,vector,numeric
from uvrh5_exports import axis_method as exported_axis_method
from uvrh5_labels import BlackLabels
from uvrh5_drag import SurfaceEditing
from uvrh5_axis_policy import normalize_settings,preserve_points

HOME=Path(__file__).resolve().parent


class ReviewTool(SurfaceEditing,scene.ReviewTool):
    def __init__(self,*args,**kwargs):
        self.bank_markers={}; self.option_boxes={}; self._selecting=False; self._restoring=False; self.black_labels=None; self.frame_markers={}
        self.init_surface_editing()
        self._axis_policy_recomputed=False
        super().__init__(*args,**kwargs)
        self.audit_label.setText(str(self.audit_label.text)+'\n자동 장축: 시상·관상 모두 0.5° → 1° → 1.5° → 2° 순으로 조사하고 없으면 전체 중심곡선을 사용합니다. U/R/S 표면 수정점은 보존합니다.')

    def load(self,index,proposal=None):
        index=max(0,min(int(index),len(self.cases)-1))
        if self._dirty_points and not self._redetecting: self.flush_point_draft(force=True)
        if not self._redetecting: self.axis_detection_error=None
        if int(index)!=getattr(self,'index',-1) and proposal is None:
            self.settings={**proposals.DEFAULTS,**volume_axis.DEFAULTS}; self.axis_auto.setChecked(True)
        if proposal is None:
            saved=self.store.get(self.cases[int(index)]['case_id']) or {}
            if saved.get('csv_restore_row'):
                row=saved['csv_restore_row']
                self.settings['volume_fit_mode']=mode_from_method(row['axis_method'])
                manual=row['axis_method'].removeprefix('ulna_')=='manual_10mm_RANSAC'
                self.settings['shaft_from_distal_mm']=numeric(row,'axis_near_mm') if manual else None
                self.settings['shaft_to_distal_mm']=numeric(row,'axis_far_mm') if manual else None
        for combo in self.option_boxes.values():
            combo.blockSignals(True); combo.clear(); combo.blockSignals(False)
        self._axis_policy_recomputed=False
        result=super().load(index,proposal)
        if self._axis_policy_recomputed and not self.load_errors:
            self.record=None; self._dirty_points=True; self.flush_point_draft(force=True)
        return result

    def _build_ui(self,show):
        q=self.qt; self.settings={**proposals.DEFAULTS,**self.settings,**volume_axis.DEFAULTS}
        self.dock=q.QDockWidget('UV / RH — 후보 선택 · 확인/실패 · 저장',self.slicer.util.mainWindow())
        self.dock.setMinimumWidth(360); scroll=q.QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(q.Qt.ScrollBarAlwaysOff)
        body=q.QWidget(); body.setMinimumWidth(0); body.setSizePolicy(q.QSizePolicy.Ignored,q.QSizePolicy.Preferred)
        layout=q.QVBoxLayout(body); layout.setContentsMargins(8,8,8,8); scroll.setWidget(body); self.dock.setWidget(scroll)
        self.panel_scroll=scroll; self.panel_body=body
        self.round_selector=q.QComboBox(); self.round_selector.addItems(['1회 측정 수정','2회 측정 수정'])
        self.round_selector.setCurrentIndex(max(0,int(self.measurement_round or 1)-1))
        self.round_open=q.QPushButton('선택 회차 열기'); self.round_open.clicked.connect(self.switch_round)
        self.round_open.setMaximumWidth(120)
        row=q.QHBoxLayout(); row.addWidget(self.round_selector,1); row.addWidget(self.round_open,0); layout.addLayout(row)
        self.round_selector.setEnabled(self.measurement_round is not None); self.round_open.setEnabled(self.measurement_round is not None)
        # Soft break opportunities affect the display only; the stored file
        # path remains untouched and is available in full in the tooltip.
        path_text=str(self.store.csv_path)
        for delimiter in ('\\','/','_','.'): path_text=path_text.replace(delimiter,delimiter+'\u200b')
        self.round_path=q.QLabel('저장 CSV: '+path_text); self.round_path.setToolTip(str(self.store.csv_path)); self.round_path.setWordWrap(True); layout.addWidget(self.round_path)
        self.audit_label=q.QLabel(); self.audit_label.setWordWrap(True); layout.addWidget(self.audit_label)
        self.title=q.QLabel(); self.title.setWordWrap(True); self.title.setStyleSheet('font-weight:bold;font-size:14px'); layout.addWidget(self.title)
        self.status=q.QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.preview=q.QLabel(); self.preview.setWordWrap(True); self.preview.setStyleSheet('font-size:15px;font-weight:bold;color:black;background:#fff6d9;padding:6px'); layout.addWidget(self.preview)
        self.axis_summary=q.QLabel(); self.axis_summary.setWordWrap(True); layout.addWidget(self.axis_summary)
        self.fit_mode=q.QComboBox(); self.fit_mode.addItems(['자동 안정 10 mm — 0.5° 우선' if mode=='auto_10mm' else label for mode,label in volume_axis.AXIS_MODES])
        self.fit_mode.setToolTip('요골 또는 척골: 두 면 모두 0.5° → 1° → 1.5° → 2° 미만 순으로 탐색, 없으면 전체 중심곡선. 척골은 직접 선택하는 대안이며 자동으로 전환하지 않습니다.')
        self.fit_mode.currentIndexChanged.connect(self.axis_mode_changed)
        layout.addWidget(self.fit_mode)
        self.refit=q.QPushButton('장축과 후보 다시 제안'); self.refit.clicked.connect(self.redetect); layout.addWidget(self.refit)
        row=q.QHBoxLayout()
        for text,fn in [('이전',lambda:self.navigate(-1)),('다음',lambda:self.navigate(1)),('미검토',self.next_unreviewed)]:
            button=q.QPushButton(text); button.clicked.connect(fn); row.addWidget(button)
        layout.addLayout(row); row=q.QHBoxLayout(); row.addWidget(q.QLabel('사례 번호'))
        self.jump=q.QSpinBox(); self.jump.setRange(1,len(self.cases)); self.jump.setMaximumWidth(90); row.addWidget(self.jump)
        button=q.QPushButton('이동'); button.clicked.connect(lambda:self.load(self.jump.value-1)); row.addWidget(button); layout.addLayout(row)
        self.filter=q.QCheckBox('실패/미검토만 탐색'); layout.addWidget(self.filter)
        self.confirmations={}; self.problem_widgets={}; self.focus_buttons={}
        for key in ('U','R','S','axis'):
            group=q.QGroupBox({'U':'U · 척골두','R':'R · 시상절흔 원위 경계','S':'S · 요골 경상돌기','axis':'장축 · 근위 → 원위'}[key]); v=q.QVBoxLayout(group)
            row=q.QHBoxLayout()
            if key!='axis':
                choice=q.QComboBox()
                choice.currentIndexChanged.connect(lambda index,k=key:self.select_option(k,int(index)))
                self.option_boxes[key]=choice; v.addWidget(choice)
                button=q.QPushButton('CT 위치'); button.clicked.connect(lambda checked=False,k=key:self.focus(k)); self.focus_buttons[key]=button; row.addWidget(button)
            normal=q.QCheckBox('확인'); failed=q.QCheckBox('실패'); row.addWidget(normal); row.addWidget(failed); v.addLayout(row)
            self.confirmations[key]=normal
            reason=q.QComboBox(); reason.addItem('기본/예비 후보 모두 부적절'); reason.addItems(scene.REASONS[key])
            detail=q.QLineEdit(); detail.setPlaceholderText('추가 사유 (선택)'); reason.hide(); detail.hide()
            normal.toggled.connect(lambda on,k=key:self._normal_changed(k,on))
            failed.toggled.connect(lambda on,k=key:self._failed_changed(k,on))
            v.addWidget(reason); v.addWidget(detail); self.problem_widgets[key]=(failed,reason,detail); layout.addWidget(group)
        # Compatibility objects for scene-only helpers; no reviewer widget or
        # reviewer requirement exists in this UI or the exported table.
        self.reviewer=SimpleNamespace(text='')
        row=q.QHBoxLayout(); self.all_options=q.QCheckBox('예비점 모두 표시'); self.all_options.setChecked(True); self.all_options.toggled.connect(self.update_marker_styles); row.addWidget(self.all_options)
        self.roi_toggle=q.QCheckBox('선택 영역'); self.roi_toggle.toggled.connect(self.toggle_rois); row.addWidget(self.roi_toggle)
        self.label_toggle=q.QCheckBox('원본 라벨'); self.label_toggle.toggled.connect(self.toggle_label); row.addWidget(self.label_toggle); layout.addLayout(row)
        row=q.QHBoxLayout(); self.surface_edit=q.QCheckBox('선택점 표면에서 이동'); self.surface_edit.setChecked(True)
        self.surface_edit.toggled.connect(self.update_edit_locks); row.addWidget(self.surface_edit); layout.addLayout(row)
        row=q.QHBoxLayout(); row.addWidget(q.QLabel('글자 크기')); self.font_size=q.QSpinBox(); self.font_size.setRange(12,30); self.font_size.setValue(21); self.font_size.setMaximumWidth(90)
        self.font_size.valueChanged.connect(lambda size:self.sync_black_labels()); row.addWidget(self.font_size); layout.addLayout(row)
        self.coordinates=q.QLabel(); self.coordinates.setWordWrap(True); layout.addWidget(self.coordinates)
        advanced=q.QGroupBox('장축 구간 / 상세'); advanced.setToolTip('필요할 때 펼치기'); advanced.setCheckable(True); advanced.setChecked(False)
        av=q.QVBoxLayout(advanced); self.advanced_body=q.QWidget(); form=q.QFormLayout(self.advanced_body)
        form.setRowWrapPolicy(q.QFormLayout.WrapAllRows)
        self.axis_auto=q.QCheckBox('자동 선택\n(해제하면 아래 구간 사용)'); self.axis_auto.setChecked(True); form.addRow(self.axis_auto)
        self.near=q.QDoubleSpinBox(); self.far=q.QDoubleSpinBox(); self.step=q.QDoubleSpinBox()
        for spin in (self.near,self.far): spin.setRange(0,300); spin.setDecimals(1)
        self.step.setRange(.3,5); self.step.setValue(1.)
        form.addRow('원위 마지막 단면에서 가까운 경계 mm',self.near); form.addRow('근위로 먼 경계 mm',self.far)
        self.step.hide()
        form.addRow(q.QLabel('원본 K 단면을 빠짐없이 탐색합니다. 좌표는 RAS mm로 변환합니다.'))
        self.frame_edit=q.QCheckBox('CRP/경상돌기 평면 기준점 편집'); self.frame_edit.toggled.connect(self.toggle_frame_edit); form.addRow(self.frame_edit)
        frame_row=q.QHBoxLayout()
        for key in ('CRP','RS'):
            button=q.QPushButton(key+' CT'); button.clicked.connect(lambda checked=False,k=key:self.focus_frame(k)); frame_row.addWidget(button)
        form.addRow(frame_row)
        button=q.QPushButton('편집한 평면 기준점으로 다시 탐색'); button.clicked.connect(self.refit_frame); form.addRow(button)
        self.all_centres_toggle=q.QCheckBox('전체 단면 중심선'); self.all_centres_toggle.setChecked(True)
        self.all_centres_toggle.toggled.connect(self.toggle_all_centres); form.addRow(self.all_centres_toggle)
        self.centre_index=q.QSpinBox(); self.centre_index.setRange(0,0); form.addRow('원본 중심점 번호',self.centre_index)
        centre_button=q.QPushButton('이 중심점의 CT 단면 보기'); centre_button.clicked.connect(self.focus_centre); form.addRow(centre_button)
        self.centres_toggle=q.QCheckBox('단면 중심점'); self.centres_toggle.setChecked(True); self.centres_toggle.toggled.connect(self.toggle_centres); form.addRow(self.centres_toggle)
        self.details=q.QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(140); form.addRow(self.details)
        av.addWidget(self.advanced_body); self.advanced_body.hide(); advanced.toggled.connect(self.advanced_body.setVisible); layout.addWidget(advanced)
        self.memo=q.QPlainTextEdit(); self.memo.setPlaceholderText('메모 (선택)'); self.memo.setMaximumHeight(55); layout.addWidget(self.memo)
        row=q.QHBoxLayout()
        self.save_button=q.QPushButton('저장하고 다음'); self.save_button.setStyleSheet('font-weight:bold;padding:8px'); self.save_button.clicked.connect(self.save_next); row.addWidget(self.save_button)
        self.all_confirm=q.QPushButton('모두 확인'); self.all_confirm.setToolTip('U·R·S·장축의 확인 체크만 변경합니다. 저장하거나 다음 사례로 이동하지 않습니다.')
        self.all_confirm.clicked.connect(self.confirm_all); row.addWidget(self.all_confirm); layout.addLayout(row)
        self.pass_button=self.save_button
        row=q.QHBoxLayout(); button=q.QPushButton('내보내기 재시도'); button.clicked.connect(self.retry_export); row.addWidget(button)
        button=q.QPushButton('종료'); button.clicked.connect(self.close); row.addWidget(button); layout.addLayout(row)
        # Content-dependent combo size hints and long unbroken paths must not
        # enlarge the scroll widget beyond the reviewer's dock width.
        for combo in body.findChildren(q.QComboBox):
            combo.setMinimumWidth(0); combo.setMinimumContentsLength(8)
            combo.setSizeAdjustPolicy(q.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(q.QSizePolicy.Expanding,q.QSizePolicy.Fixed)
        for label in body.findChildren(q.QLabel):
            label.setMinimumWidth(0); label.setSizePolicy(q.QSizePolicy.Ignored,q.QSizePolicy.Preferred)
            label.setWordWrap(True)
        layout.addStretch(1); self.slicer.util.mainWindow().addDockWidget(q.Qt.RightDockWidgetArea,self.dock); self.dock.setVisible(bool(show))

    def _normal_changed(self,key,on):
        if on: self.problem_widgets[key][0].setChecked(False)

    def _failed_changed(self,key,on):
        if on: self.confirmations[key].setChecked(False)
        _,combo,detail=self.problem_widgets[key]; combo.setVisible(bool(on)); detail.setVisible(bool(on))

    def _fingerprint(self,settings):
        return dict(mesh_hashes=self.case.get('mesh_hashes'),settings=settings,
                    label_sha256=self.case.get('label_sha256'),volume_axis_code_sha256=scene.sha(Path(volume_axis.__file__)),
                    proposal_code_sha256=scene.sha(Path(proposals.__file__)),geometry_code_sha256=scene.sha(Path(g.__file__)),version=g.VERSION)

    def _detect(self):
        self.status.setText('기본점 + 예비점 제안 중…'); self.slicer.app.processEvents()
        # Slicer arrays are KJI. The matrix maps IJK to native physical RAS.
        # Neither scanner RAS-Z nor a mesh-PCA direction becomes the axis.
        array_ijk=self.slicer.util.arrayFromVolume(self.label_node).transpose(2,1,0)
        m=vtk.vtkMatrix4x4(); self.label_node.GetIJKToRASMatrix(m)
        affine=np.array([[m.GetElement(i,j) for j in range(4)] for i in range(4)])
        if not np.allclose(affine,self.case['label_affine_RAS'],atol=1e-4):
            raise ValueError('Slicer IJK-to-RAS and audited source label affine differ; coordinate review required')
        radius_label=int(self.manifest['label_schema']['Radius'])
        try:
            axis=volume_axis.estimate_axis(array_ijk,affine,self.case['carpal_centre_RAS'],radius_label,self.settings,
                                          radius_points=g.points(self.geometry['radius']),ulna_points=g.points(self.geometry['ulna']),
                                          ulna_label=int(self.manifest['label_schema']['Ulna']))
            self.axis_detection_error=None
        except Exception as exc:
            self.axis_detection_error=f'{type(exc).__name__}: {exc}'
            raise
        self.state=proposals.build_proposals(self.geometry['radius'],self.geometry['ulna'],self.case['carpal_centre_RAS'],self.settings,axis_override=axis)
        cache=self._cache_path(); cache.write_text(json.dumps(dict(fingerprint=self._fingerprint(self.settings),detection=self.state),ensure_ascii=False,allow_nan=False),encoding='utf-8')

    def clear_case(self):
        self.stop_surface_editing(); self._dirty_points=False
        if self.black_labels: self.black_labels.close(); self.black_labels=None
        super().clear_case(); self.bank_markers={}; self.all_centres_node=None; self.centre_curve=None; self.frame_markers={}

    def render_state(self):
        self._restoring=True
        if 'options' not in self.state or self.state.get('axis',{}).get('axis_version')!=volume_axis.VERSION:
            import copy
            previous=copy.deepcopy(self.state)
            self.settings=normalize_settings(previous.get('settings',self.settings))
            if previous.get('axis',{}).get('fit_mode')!='all_slices': self.settings['volume_fit_mode']='auto_10mm'
            self.settings['shaft_from_distal_mm']=None; self.settings['shaft_to_distal_mm']=None
            self._detect()
            preserve_points(previous,self.state); self._axis_policy_recomputed=True
        self.restore_csv_snapshot()
        axis=self.state['axis']
        self.settings={**proposals.DEFAULTS,**volume_axis.DEFAULTS,**self.state.get('settings',{})}
        self.axis_auto.setChecked(self.settings.get('shaft_from_distal_mm') is None)
        self.fit_mode.setCurrentIndex(next((i for i,(mode,label) in enumerate(volume_axis.AXIS_MODES) if mode==axis.get('fit_mode')),0))
        self.axis_node=self._markup('vtkMRMLMarkupsLineNode','UVRH5 +Z proximal → distal',axis['endpoints'],(.8,.1,.8) if axis['status']=='proposed' else (1.,.6,.05))
        self.axis_node.SetNthControlPointLabel(0,'Proximal'); self.axis_node.SetNthControlPointLabel(1,'Distal (+Z)'); self.axis_node.GetDisplayNode().SetPropertiesLabelVisibility(False)
        self.axis_node.GetDisplayNode().SetPointLabelsVisibility(False)
        used=np.asarray(axis['centres']); mask=np.asarray(axis['inlier_mask'],bool)
        self.centres_node=self._markup('vtkMRMLMarkupsFiducialNode','UVRH5 RANSAC consensus centres',used[mask],(1.,.85,.1)); self.centres_node.GetDisplayNode().SetPointLabelsVisibility(False)
        self.outlier_node=self._markup('vtkMRMLMarkupsFiducialNode','UVRH5 RANSAC rejected centres',used[~mask],(1.,.32,.06)); self.outlier_node.GetDisplayNode().SetPointLabelsVisibility(False)
        self.outlier_node.GetDisplayNode().SetOccludedVisibility(True)
        if hasattr(self.centres_node.GetDisplayNode(),'SetOccludedVisibility'): self.centres_node.GetDisplayNode().SetOccludedVisibility(True)
        cc=axis['all_centres']
        self.all_centres_node=self._markup('vtkMRMLMarkupsFiducialNode','UVRH5 original volume plane centroids',cc,(.1,.65,1.))
        display=self.all_centres_node.GetDisplayNode(); display.SetGlyphScale(1.3); display.SetPointLabelsVisibility(False)
        if hasattr(display,'SetOccludedVisibility'): display.SetOccludedVisibility(True)
        for i,r in enumerate(axis['centroid_rows']): self.all_centres_node.SetNthControlPointLabel(i,f"K={r['slice_index']}")
        pp=vtk.vtkPoints(); pp.SetData(g.numpy_to_vtk(np.asarray(cc,dtype=np.float64),deep=True))
        line=vtk.vtkPolyLine(); line.GetPointIds().SetNumberOfIds(len(cc))
        for i in range(len(cc)): line.GetPointIds().SetId(i,i)
        cells=vtk.vtkCellArray(); cells.InsertNextCell(line); poly=vtk.vtkPolyData(); poly.SetPoints(pp); poly.SetLines(cells)
        self.centre_curve=self._model(poly,'UVRH5 complete native centroid curve',(.1,.65,1.),.9)
        self.centre_curve.GetDisplayNode().SetLineWidth(3)
        self.centre_index.setRange(0,len(cc)-1); self.toggle_all_centres(self.all_centres_toggle.checked)
        landmarks=axis.get('stability_frame',{}).get('landmarks',{})
        for key,point in ([('CRP',landmarks['CRP_RAS']),('RS',landmarks['styloid_RAS'])] if landmarks else []):
            marker=self._markup('vtkMRMLMarkupsFiducialNode','UVRH5 axis frame '+key,[point],(.3,.3,.3))
            marker.GetDisplayNode().SetPointLabelsVisibility(False); self.frame_markers[key]=marker
        self.frame_edit.setChecked(False)
        is_z=axis.get('fit_mode')=='image_z'; self.frame_edit.setEnabled(not is_z)
        for widget in (self.axis_auto,self.near,self.far): widget.setEnabled(not is_z)
        interval=axis.get('interval_from_distal_mm',[])
        if len(interval)==2: self.near.setValue(interval[0]); self.far.setValue(interval[1])
        for key in 'URS':
            combo=self.option_boxes[key]; combo.blockSignals(True); combo.clear()
            for i,c in enumerate(self.state['options'][key]):
                combo.addItem(('기본' if i==0 else f'예비 {i}')+' · '+c.get('title','영역 후보'))
                marker=self._markup('vtkMRMLMarkupsFiducialNode',f'UVRH5 {key}{i}',[c['point']],scene.COLORS[key]); marker.SetNthControlPointLabel(0,f'{key}{i}')
                display=marker.GetDisplayNode()
                if hasattr(display,'SetOccludedVisibility'): display.SetOccludedVisibility(True)
                if hasattr(display,'SetOccludedOpacity'): display.SetOccludedOpacity(.75)
                self.bank_markers[(key,i)]=marker
            index=min(int(self.state.get('selected_indices',{}).get(key,0)),max(0,combo.count-1)); combo.setCurrentIndex(index); combo.blockSignals(False)
            self.select_option(key,index,notify=False)
        self._restoring=False; self.update_marker_styles(); self.refresh_overlays(); self.setup_surface_editing()

    def restore_csv_snapshot(self):
        """Apply supplied CSV world coordinates without discarding rich DB data."""
        row=(self.record or {}).get('csv_restore_row')
        if not row: return
        import copy
        cfg=normalize_settings(self.state.get('settings',self.settings))
        requested=mode_from_method(row['axis_method'])
        manual=row['axis_method'].removeprefix('ulna_')=='manual_10mm_RANSAC'
        cfg['shaft_from_distal_mm']=numeric(row,'axis_near_mm') if manual else None
        cfg['shaft_to_distal_mm']=numeric(row,'axis_far_mm') if manual else None
        if self.state['axis'].get('fit_mode')!=requested or (vector(row,'axis_RAS_') is not None and exported_axis_method(self.state['axis'])!=row['axis_method']):
            cfg['volume_fit_mode']=requested
            self.settings=cfg; self._detect()
        frame=np.asarray(self.record.get('case_frame_to_world') or np.eye(4),float)
        inverse=np.linalg.inv(frame)
        for key in 'URS':
            world=vector(row,key+'_RAS_')
            if world is None: continue
            index=min(int(self.state.get('selected_indices',{}).get(key,0)),len(self.state['options'][key])-1)
            option=copy.deepcopy(self.state['options'][key][index])
            option.update(point=(inverse@np.r_[world,1.])[:3].tolist(),manual_surface_edit=True,
                          preserved_reviewed_point=True,title='선택 CSV 복원점',csv_source=self.record['csv_restore_source'])
            self.state['options'][key][index]=option
            self.state['selected_indices'][key]=index; self.state['candidates'][key]=option
        world_axis=vector(row,'axis_RAS_'); axis=self.state['axis']
        if world_axis is not None:
            local=frame[:3,:3].T@np.asarray(world_axis)
            near=numeric(row,'axis_near_mm'); far=numeric(row,'axis_far_mm')
            interval_changed=near is not None and far is not None and not np.allclose([near,far],axis.get('interval_from_distal_mm',[]),atol=1e-7,rtol=0)
            if interval_changed or not np.allclose(local,axis['a'],atol=1e-9,rtol=0):
                origin=np.asarray(axis['origin']); normal=np.asarray(axis['native_plane_normal_RAS'])
                ends=np.asarray(axis['endpoints']); denominator=float(local@normal)
                levels=(ends-origin)@normal
                if near is not None and far is not None:
                    distal=(np.asarray(axis['all_centres'])[-1]-origin)@normal
                    levels=np.array([distal-far,distal-near])
                axis['endpoints']=(origin+levels[:,None]/denominator*local if abs(denominator)>1e-8 else np.vstack((origin-5*local,origin+5*local))).tolist()
                axis.update(a=local.tolist(),centres=[],inlier_mask=[],inlier_indices=[],used_plane_count=0,
                            status='provisional',csv_axis_restored=True)
                for r in axis['centroid_rows']: r['used_for_fit']=False
                axis['warnings'].append('선택 CSV의 저장 축을 복원했습니다. CSV에는 RANSAC 합의점 정보가 없어 이를 새 피팅 결과로 표시하지 않습니다.')
            if near is not None and far is not None:
                axis['interval_from_distal_mm']=[near,far]
                extent=axis['native_z_extent_mm']; axis['interval_from_proximal_mm']=[extent-far,extent-near]
            method=row['axis_method'].removeprefix('ulna_')
            if method.startswith('stable_10mm_RANSAC_'):
                axis['interval_selection']='first_proximal_to_distal_stable_10mm'
                axis['applied_threshold_deg']=float(method.removeprefix('stable_10mm_RANSAC_').removesuffix('deg'))
            elif method=='manual_10mm_RANSAC': axis['interval_selection']='manual_nearest_native_start_10mm'
            elif method=='full_sections_RANSAC_lt10mm': axis['interval_selection']='shorter_than_10mm_full_curve_preview'
            elif method=='full_sections_RANSAC': axis['interval_selection']='reviewer_selected_full_curve_RANSAC'
            axis['csv_restore_source']=self.record['csv_restore_source']
        self.state['settings']['volume_fit_mode']=requested

    def switch_round(self):
        selected=int(self.round_selector.currentIndex)+1
        if selected==self.measurement_round or self.closed: return
        try:
            start(manifest=self.manifest_path,output=self.session['root'],show=True,
                  manage_sessions=True,measurement_round=selected)
        except Exception as exc:
            self.slicer.util.errorDisplay(str(exc))

    def select_option(self,key,index,notify=True):
        if self._selecting or not self.state or 'options' not in self.state: return
        options=self.state['options'][key]
        if index<0 or index>=len(options): return
        self._selecting=True
        try:
            self.state.setdefault('selected_indices',{})[key]=index; self.state['candidates'][key]=options[index]
            marker=self.bank_markers.get((key,index))
            if marker: self.markers[key]=marker
            if key in self.patches:
                n=self.patches.pop(key)
                if n.GetScene(): self.slicer.mrmlScene.RemoveNode(n)
            ids=options[index].get('roi_vertex_ids',[])
            if ids:
                p=g.patch_polydata(self.geometry['ulna' if key=='U' else 'radius'],ids)
                self.patches[key]=self._model(p,'UVRH5 selected patch '+key,scene.COLORS[key],.45)
                self.patches[key].GetDisplayNode().SetVisibility(bool(self.roi_toggle.checked))
            if notify and not self._restoring:
                self.confirmations[key].setChecked(False); self.problem_widgets[key][0].setChecked(False)
                self.record=None
                for line in self.distance_lines:
                    if line.GetScene(): self.slicer.mrmlScene.RemoveNode(line)
                self.distance_lines=[]
                if self.surface_locks and not self.loading and not self._redetecting:
                    self._dirty_points=True
                    if self._draft_timer: self._draft_timer.start()
            self.update_marker_styles(); self.refresh_overlays()
            if not self._restoring:
                self.update_status()
                if notify: self.focus(key)
        finally: self._selecting=False

    def update_marker_styles(self,*_):
        if not self.state or 'options' not in self.state: return
        for (key,index),node in self.bank_markers.items():
            selected=index==self.state['selected_indices'].get(key,0); display=node.GetDisplayNode()
            display.SetGlyphScale(3.8 if selected else 2.3); display.SetTextScale(3.); display.SetPointLabelsVisibility(False)
            display.SetOpacity(1.); display.SetVisibility(selected or bool(self.all_options.checked))
        if not self._restoring: self.sync_black_labels()
        self.update_edit_locks()

    def confirm_all(self):
        for box in self.confirmations.values(): box.setChecked(True)
        self.update_status()

    def restore_form(self,record):
        self._restoring=True
        for key,index in record.get('selected_indices',record.get('detection',{}).get('selected_indices',{})).items():
            if key in self.option_boxes and index<self.option_boxes[key].count:
                self.option_boxes[key].setCurrentIndex(int(index)); self.select_option(key,int(index),notify=False)
        self.memo.setPlainText(record.get('memo',''))
        for key,box in self.confirmations.items(): box.setChecked(bool(record.get('confirmed',{}).get(key,False)))
        for key,problem in record.get('problems',{}).items():
            if key in self.problem_widgets:
                check,combo,detail=self.problem_widgets[key]; check.setChecked(True)
                i=combo.findText(problem['reason']); combo.setCurrentIndex(i if i>=0 else 0); detail.setText(problem.get('detail',''))
        self._restoring=False

    def update_status(self):
        saved=self.store.get(self.case['case_id']); state=saved['status'] if saved else 'unreviewed'
        self.save_button.setEnabled(True); self.refit.setEnabled(bool(self.geometry) and not self.load_errors)
        self.status.setText('저장 상태: '+state+(' · 점 좌표 저장 대기' if self._dirty_points else '')+(' · 판독 미확정' if saved and self.record is None else '')+
                            ('\nUV {:+.3f} mm · RH {:+.3f} mm'.format(self.record['UV_mm'],self.record['RH_mm']) if self.record and self.record['status']=='passed' else '')+
                            ('\n내보내기 대기: '+self.store.export_error if self.store.export_error else ''))
        if self.measurement_round:
            case_ids={case['case_id'] for case in self.cases}
            completed=sum(key in case_ids and status in ('passed','held','failed')
                          for key,status in self.store.review_statuses().items())
            progress=f'\n{self.measurement_round}회 판독 완료 {completed}/{len(self.cases)}'
            if completed==len(self.cases) and self.measurement_round==1:
                progress+='\n1회 CSV를 보관 위치로 이동한 뒤 같은 실행문을 실행하면 2회 측정을 시작합니다.'
            self.status.setText(str(self.status.text)+progress)
        axis=(self.state or {}).get('axis',{}); lines=[]
        current=self.current_points()
        for key in 'URS':
            self.focus_buttons[key].setEnabled(key in current)
            p=current.get(key); lines.append(key+': '+(', '.join(f'{z:.2f}' for z in p)+' RAS mm' if p is not None else '입력/메시 오류'))
        is_z=axis.get('fit_mode')=='image_z'
        bone='척골' if axis.get('axis_reference_bone')=='ulna' else '요골'
        mode='전체 단면' if axis.get('fit_mode','').endswith('all_slices') else '골간부 구간'
        if is_z: lines.append('장축 대안: 원본 CT Z축 · 피팅 구간 없음')
        else: lines.append(f"장축: {bone} {mode} 중심 피팅 · {axis.get('used_plane_count',0)}/{axis.get('input_plane_count',0)}단면")
        if axis.get('status')!='proposed' and not is_z: lines.append('중심선/직선 오차 또는 구간 확인 필요')
        self.coordinates.setText('\n'.join(lines))
        if is_z:
            summary='현재: 원본 CT Z축 (K 방향) — 보조 투영 측정\nRANSAC 피팅 / 10 mm 안정성 판정 미적용'
            summary+=f"\n요골 원본 K 방향 범위 {axis['native_z_extent_mm']:.2f} mm · 근위→원위 방향 확인"
        elif axis.get('shorter_than_10mm'):
            summary=f"주의: {bone} K 방향 길이 {axis['native_z_extent_mm']:.2f} mm < 10 mm. 전체 축만 표시합니다."
        else:
            summary='현재: '+axis.get('selection_label','장축 확인 필요')
            counts=axis.get('stable_window_counts',{})
            if counts: summary+='\n적합 구간: '+' / '.join(f'{t:g}° {counts.get(str(t),0)}개' for t in volume_axis.STABILITY_LEVELS)
        if 'native_z_extent_mm' in axis and not is_z: summary+=f"\nK 방향 길이 {axis['native_z_extent_mm']:.2f} mm · 근위 기준 구간 {axis['interval_from_proximal_mm'][0]:.2f}–{axis['interval_from_proximal_mm'][1]:.2f} mm"
        if 'stability_frame' in axis and axis.get('applied_threshold_deg') is not None:
            angles=volume_axis.projected_angles(axis['a'],axis['stability_frame'])
            summary+=f"\n기준축 대비 관상 {abs(angles['coronal_deg']):.3f}° · 시상 {abs(angles['sagittal_deg']):.3f}°"
        elif axis.get('applied_threshold_deg') is None and not is_z: summary+='\n전체 축 또는 수동 구간: 자동 10 mm 각도 조건을 적용한 선택이 아닙니다.'
        self.axis_summary.setText(summary)
        try:
            a=self.current_axis(); p=self.current_points(); values=g.measure(p['U'],p['R'],p['S'],a)
            self.preview.setText('현재 배치 미리보기 (미확정)\nUV {:+.3f} mm   RH {:+.3f} mm'.format(values['UV_mm'],values['RH_mm']))
        except Exception: self.preview.setText('현재 배치 미리보기: 점/축을 불러올 수 없습니다.')
        diagnostic=list(self.load_errors)+self.case.get('input_warnings',[])+axis.get('warnings',[])
        if 'rms_mm' in axis:
            diagnostic.insert(0,f"직선 피팅 RMS {axis['rms_mm']:.3f} mm · 원본 단면 법선과의 각도 {axis['tilt_from_native_plane_normal_deg']:.1f}° · 사용 구간 {axis['interval_from_distal_mm']} mm")
        for key,c in (self.state or {}).get('candidates',{}).items(): diagnostic+=['['+key+'] '+s for s in c.get('warnings',[])]
        self.details.setPlainText('\n'.join(diagnostic))

    def redetect(self):
        import copy
        reviewed=self.record or self.store.get(self.case['case_id']) or {}
        selected=dict((self.state or {}).get('selected_indices',{}))
        overrides={(k,i):copy.deepcopy(option) for k,bank in (self.state or {}).get('options',{}).items()
                   for i,option in enumerate(bank) if option.get('manual_surface_edit') or option.get('preserved_reviewed_point') or
                   (selected.get(k)==i and reviewed.get('world_points',{}).get(k) is not None)}
        for option in overrides.values(): option['preserved_reviewed_point']=True
        choices=dict((self.state or {}).get('selected_indices',{}))
        frame_matrix=scene.matrix_world(self.models['radius']) if self.models else None
        self._redetecting=True
        try: success=self._redetect_impl()
        finally: self._redetecting=False
        if not success: return
        if not self.geometry or self.load_errors: return
        self._snapping=True
        try:
            for (key,index),option in overrides.items():
                self.state['options'][key][index]=option
                self.bank_markers[(key,index)].SetNthControlPointPosition(0,*option['point'])
                self.option_boxes[key].setItemText(index,('기본' if index==0 else f'예비 {index}')+' · 수동 수정')
            for key,index in choices.items():
                self.option_boxes[key].setCurrentIndex(index); self.select_option(key,index,notify=False)
            if frame_matrix is not None:
                m=vtk.vtkMatrix4x4()
                for i in range(4):
                    for j in range(4): m.SetElement(i,j,float(frame_matrix[i,j]))
                self.frame.SetMatrixTransformToParent(m)
        finally: self._snapping=False
        self._dirty_points=True; self.refresh_overlays(); self.flush_point_draft(force=True)

    def _redetect_impl(self):
        if not self.geometry: return False
        if self.load_errors:
            # An axis-fit failure must leave the alternative-bone/Z choices
            # usable. Genuine file/geometry audit errors still block review.
            fit_error=getattr(self,'axis_detection_error',None)
            if not fit_error or any(error!=fit_error for error in self.load_errors): return False
            self.load_errors=[]
        self.settings['section_step_mm']=float(self.step.value)
        self.settings['volume_fit_mode']=volume_axis.AXIS_MODES[self.fit_mode.currentIndex][0]
        if self.axis_auto.checked:
            self.settings['shaft_from_distal_mm']=None; self.settings['shaft_to_distal_mm']=None
        else:
            self.settings['shaft_from_distal_mm']=float(self.near.value); self.settings['shaft_to_distal_mm']=float(self.far.value)
            if abs(self.far.value-self.near.value-10.)>1e-5:
                self.slicer.util.warningDisplay('수동 피팅 구간도 정확히 10 mm로 지정하십시오.'); return False
        self._detect(); self.load(self.index,proposal=self.state)
        return not self.load_errors

    def axis_mode_changed(self,index):
        if self._restoring or self.loading or self._redetecting or not self.geometry: return
        self.axis_auto.setChecked(True)
        try: self.redetect()
        except Exception as exc:
            self.last_error=traceback.format_exc(); self.slicer.util.warningDisplay(str(exc))

    def toggle_frame_edit(self,on):
        for node in self.frame_markers.values(): node.SetLocked(not bool(on))

    def focus_frame(self,key):
        node=self.frame_markers.get(key)
        if node:
            p=scene.point_world(node); self.slicer.modules.markups.logic().JumpSlicesToLocation(*map(float,p),True)

    def refit_frame(self):
        if not self.frame_markers: return
        inv=np.linalg.inv(scene.matrix_world(self.frame_markers['CRP']))
        for key,setting in [('CRP','axis_CRP_RAS'),('RS','axis_styloid_RAS')]:
            p=scene.point_world(self.frame_markers[key]); self.settings[setting]=(inv@np.r_[p,1.])[:3].tolist()
        self.redetect()

    def sync_black_labels(self):
        if self._restoring or not self.bank_markers: return
        if self.black_labels is None: self.black_labels=BlackLabels(self.slicer)
        entries={}
        for (key,index),node in self.bank_markers.items():
            selected=index==self.state.get('selected_indices',{}).get(key,0)
            entries[f'{key}{index}']=dict(text=f'{key}{index}'+('*' if selected else ''),
                point=lambda n=node:scene.point_world(n),font=int(self.font_size.value)+(2 if selected else 0),selected=selected,
                visible=selected or bool(self.all_options.checked),offset=(14,14))
        for key,node in self.frame_markers.items():
            entries['frame_'+key]=dict(text='CRP?' if key=='CRP' else 'RS-axis?',point=lambda n=node:scene.point_world(n),font=int(self.font_size.value)-1,offset=(12,-28))
        for node in self.distance_lines:
            key=node.GetAttribute('UVRH5.metric')
            if key:
                entries['metric_'+key]=dict(text=node.GetName(),point=lambda n=node:(scene.point_world(n,0)+scene.point_world(n,1))/2.,font=int(self.font_size.value)+1,selected=True,offset=(20,-24))
        self.black_labels.set_entries(entries)

    def refresh_overlays(self):
        a=self.current_axis()
        if a is None: return
        x,y=g.basis(a); p=self.current_points()
        for key,point in p.items():
            point=np.asarray(point); plane=vtk.vtkPlaneSource(); half=27.
            plane.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
            plane.SetOrigin(point-half*x-half*y); plane.SetPoint1(point+half*x-half*y); plane.SetPoint2(point-half*x+half*y); plane.Update()
            if key in self.planes: self.planes[key].SetAndObservePolyData(plane.GetOutput())
            else: self.planes[key]=self._model(plane.GetOutput(),'UVRH5 plane '+key,scene.COLORS[key],.17,parent=False)
        if len(p)==3:
            values=g.measure(p['U'],p['R'],p['S'],a); lines=g.projected_lines(p['U'],p['R'],p['S'],a)
            if not self.distance_lines:
                for key,ends in lines.items():
                    node=self._markup('vtkMRMLMarkupsLineNode',key,ends,(.85,.12,.12) if key=='UV' else (.15,.35,.85),parent=False)
                    node.SetAttribute('UVRH5.metric',key); display=node.GetDisplayNode()
                    display.SetPointLabelsVisibility(False); display.SetPropertiesLabelVisibility(False); self.distance_lines.append(node)
            for node in self.distance_lines:
                key=node.GetAttribute('UVRH5.metric'); node.SetName(f'{key} {values[key+"_mm"]:+.3f} mm (preview)')
                for j,point in enumerate(lines[key]): node.SetNthControlPointPositionWorld(j,*point)
        self.sync_black_labels()

    def toggle_all_centres(self,on):
        for node in (getattr(self,'all_centres_node',None),getattr(self,'centre_curve',None)):
            if node and node.GetScene(): node.GetDisplayNode().SetVisibility(bool(on))

    def toggle_centres(self,on):
        super().toggle_centres(on)
        node=getattr(self,'outlier_node',None)
        if node and node.GetScene(): node.GetDisplayNode().SetVisibility(bool(on))

    def focus_centre(self):
        node=getattr(self,'all_centres_node',None)
        if node and node.GetScene():
            point=scene.point_world(node,int(self.centre_index.value))
            self.slicer.modules.markups.logic().JumpSlicesToLocation(*map(float,point),True)

    def next_unreviewed(self):
        for step in range(1,len(self.cases)+1):
            i=(self.index+step)%len(self.cases); r=self.store.get(self.cases[i]['case_id'])
            if r is None or r.get('status') in ('needs_axis_review','edited'): self.load(i); return
        self.status.setText('전체 사례의 새 축 판독이 저장되었습니다.')

    def _review_record(self):
        record=super()._review_record(); record.pop('reviewer',None)
        for key,(check,combo,detail) in self.problem_widgets.items():
            if check.checked: record['problems'][key]=dict(reason=str(combo.currentText),detail=str(detail.text).strip())
        record['selected_indices']=dict(self.state.get('selected_indices',{}))
        record['selected_candidate_provenance']={k:self.state['options'][k][i] for k,i in record['selected_indices'].items()}
        record['code_sha256']={p.name:scene.sha(p) for p in HOME.glob('uvrh5_*.py')}
        record['surface_edit_policy']='v5 selected U constrained to ulna; R/S to radius; native target-mesh triangles, world RAS mm export'
        record['axis_policy_version']=volume_axis.VERSION
        return record

    def validate_pass(self,record):
        if self.load_errors: raise ValueError('입력 오류: '+ '; '.join(self.load_errors))
        if len(record['world_points'])!=3 or record['world_axis'] is None: raise ValueError('유효한 메시와 후보점/축이 필요합니다.')
        if record['case_frame_to_world'] is None: raise ValueError('비선형 변환을 사용할 수 없습니다.')
        is_z=self.state['axis'].get('fit_mode')=='image_z'
        required_method='native_CT_Z_axis' if is_z else 'native_label_plane_centroids_RANSAC_10mm_stability'
        if self.state['axis'].get('method')!=required_method: raise ValueError('선택한 방식에 맞는 축이 필요합니다.')
        expected_mode=volume_axis.AXIS_MODES[self.fit_mode.currentIndex][0]
        if expected_mode!=self.state['axis']['fit_mode']: raise ValueError('축 방식 변경 후 장축과 후보 다시 제안을 누르십시오.')
        expected_bone='ulna' if expected_mode.startswith('ulna_') else 'radius'
        if self.state['axis'].get('axis_reference_bone','radius')!=expected_bone:
            raise ValueError('선택한 장축의 기준 뼈가 목록 선택과 다릅니다.')
        landmarks=self.state['axis'].get('stability_frame',{}).get('landmarks',{})
        for key,field in ([] if is_z else [('CRP','CRP_RAS'),('RS','styloid_RAS')]):
            node=self.frame_markers[key]; actual=np.zeros(3); node.GetNthControlPointPosition(0,actual)
            if np.linalg.norm(actual-np.asarray(landmarks[field]))>1e-5: raise ValueError('CRP/경상돌기를 편집한 뒤 평면 기준점으로 다시 탐색을 누르십시오.')
        if self.state['axis'].get('tilt_from_native_plane_normal_deg',90)>self.settings['volume_max_axis_tilt_deg']:
            raise ValueError('장축이 원본 단면 방향에 비해 과도하게 기울어져 있습니다. 피팅 구간을 재지정하거나 장축 실패로 저장하세요.')
        m=np.asarray(record['case_frame_to_world']); rot=m[:3,:3]
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rot),1.,atol=1e-6): raise ValueError('공통 강체변환만 사용할 수 있습니다.')
        for node in list(self.models.values())+[self.ct_node,self.label_node,self.axis_node]+list(self.markers.values()):
            if node and not np.allclose(scene.matrix_world(node),m,atol=1e-6): raise ValueError('CT·뼈·점·축의 변환이 서로 다릅니다.')
        for key,p in record['world_points'].items():
            poly=scene.world_polydata(self.models['ulna' if key=='U' else 'radius'])
            if g.surface_distance(poly,p)[0]>self.settings['point_surface_tolerance_mm']: raise ValueError(key+'가 측정 메시 위에 없습니다.')
            expected=rot@np.asarray(self.state['candidates'][key]['point'])+m[:3,3]
            if np.linalg.norm(expected-p)>1e-4: raise ValueError('점을 임의 이동하지 말고 후보 목록에서 선택하세요.')
        expected_axis=rot@np.asarray(self.state['axis']['a'])
        if np.linalg.norm(expected_axis-record['world_axis'])>1e-5: raise ValueError('장축을 임의 이동하지 말고 구간 재추정을 사용하세요.')
        record['world_mesh_hashes']={k:g.mesh_hash(scene.world_polydata(n)) for k,n in self.models.items()}

    def save_decision(self,status=None,advance=False):
        if self._draft_timer: self._draft_timer.stop()
        record=self._review_record()
        if status is None: status='failed' if record['problems'] else 'passed'
        if status=='passed': self.validate_pass(record)
        self.record=self.store.save(self.case,record,status); self.proposal_from_status=None
        self._dirty_points=False
        if status!='passed':
            for line in self.distance_lines:
                if line.GetScene(): self.slicer.mrmlScene.RemoveNode(line)
            self.distance_lines=[]
        self.refresh_overlays(); self.update_status()
        if advance: self.navigate(1)
        return self.record

    def close(self):
        if not self.closed: self.flush_point_draft(force=True)
        super().close()

    def save_next(self):
        if self.loading or self.closed: return
        try:
            self.save_decision(advance=True)
        except Exception as exc:
            self.last_error=traceback.format_exc(); self.slicer.util.warningDisplay(str(exc))


_active=None


def import_legacy_once(legacy,destination):
    legacy=Path(legacy); destination=Path(destination)
    if destination.exists() or not legacy.is_file(): return False
    destination.parent.mkdir(parents=True,exist_ok=True)
    source=sqlite3.connect(legacy.resolve().as_uri()+'?mode=ro',uri=True)
    target=sqlite3.connect(str(destination))
    source.backup(target); target.close(); source.close(); return True


def invalidate_imported_axes(destination):
    """Only the NEW copied database is changed; old decisions remain in events."""
    from datetime import datetime,timezone
    db=sqlite3.connect(str(destination)); now=datetime.now(timezone.utc).isoformat()
    try:
        with db:
            for case_id,raw in db.execute('SELECT case_id,record FROM reviews').fetchall():
                old=json.loads(raw)
                db.execute('INSERT INTO events(case_id,time,status,record) VALUES(?,?,?,?)',
                           (case_id,now,'pre_v4_axis_review_archived',raw))
                record=dict(case_id=case_id,status='needs_axis_review',UV_mm=None,RH_mm=None,
                            reviewed_at='',confirmed={},problems={},world_points={},detection={},
                            axis={},selected_indices={},memo='Previous axis and points require v4 RANSAC review.',
                            previous_status=old.get('status'),previous_reviewed_at=old.get('reviewed_at'))
                db.execute('UPDATE reviews SET status=?,UV=NULL,RH=NULL,record=? WHERE case_id=?',
                           ('needs_axis_review',json.dumps(record,ensure_ascii=False),case_id))
            db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('axis_version',json.dumps(volume_axis.VERSION)))
    finally: db.close()


def start(manifest=None,output=None,resume='last',show=True,import_previous=False,manage_sessions=None,measurement_round=None):
    global _active
    import uvrh5_sessions as sessions
    root=Path(output or HOME/'results')
    managed=(output is None or root.resolve()==(HOME/'results').resolve() or measurement_round is not None) if manage_sessions is None else bool(manage_sessions)
    if managed and measurement_round is None and show and all((root/sessions.csv_name(n)).is_file() for n in (1,2)):
        import qt,slicer
        state=json.loads((root/sessions.STATE).read_text(encoding='utf-8')) if (root/sessions.STATE).exists() else {}
        dialog=qt.QInputDialog(slicer.util.mainWindow()); dialog.setWindowTitle('수정할 측정 회차 선택')
        dialog.setLabelText('선택한 CSV의 점과 축을 불러오고, 저장도 그 회차 CSV에만 반영합니다.')
        choices=['1회 측정 수정','2회 측정 수정']; dialog.setComboBoxItems(choices); dialog.setComboBoxEditable(False)
        dialog.setTextValue(choices[int(state.get('active_round',1))-1])
        if not dialog.exec(): return _active
        measurement_round=choices.index(str(dialog.textValue()))+1
    for module_name in ('uv_rh_slicer','uvrh2_slicer','uvrh3_slicer','uvrh4_slicer'):
        previous=sys.modules.get(module_name)
        if previous and getattr(previous,'_active',None) and not previous._active.closed: previous._active.close()
    if _active and not _active.closed: sessions.close_for_restart(_active)
    session=None; csv_path=None; round_number=None
    if managed:
        cases=json.loads(Path(manifest or HOME/'input_manifest.json').read_text(encoding='utf-8'))['cases']
        session=sessions.choose(root,cases,number=measurement_round); folder=session['folder']; csv_path=session['csv_path']; round_number=session['number']
        # Session stores never import the previous round's reviewed landmarks.
        import_previous=False
    else: folder=root
    destination=folder/'UV_RH_진행상태.sqlite3'
    if import_previous:
        for old_folder in ('uv_rh_review_v4','uv_rh_review_v3','uv_rh_review_v2','uv_rh_review'):
            legacy=HOME.parent/old_folder/'results/UV_RH_진행상태.sqlite3'
            if import_legacy_once(legacy,destination):
                if old_folder!='uv_rh_review_v4': invalidate_imported_axes(destination)
                break
    if session:
        statuses=sessions.status_by_id(destination)
        first_pending=next((c['case_id'] for c in cases if statuses.get(c['case_id']) not in sessions.FINAL_STATUSES),None)
        if session['new_round']: resume='first'
        elif first_pending and resume=='last':
            # Continue an edited current case; otherwise jump to the first
            # unreviewed case when new cases have been added.
            db=sqlite3.connect(destination.resolve().as_uri()+'?mode=ro',uri=True) if destination.exists() else None
            last=None
            if db:
                has_meta=db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
                row=db.execute("SELECT value FROM meta WHERE name='last_case_id'").fetchone() if has_meta else None
                db.close()
                last=json.loads(row[0]) if row else None
            if statuses.get(last)!='edited': resume='unreviewed'
    _active=ReviewTool(manifest or HOME/'input_manifest.json',folder,show=show,resume=resume,
                       export_csv_path=csv_path,measurement_round=round_number)
    if session:
        sessions.mark_exported(session)
        _active.session=session
        print(f"[UV/RH] {round_number}회 측정 · 결과 CSV: {csv_path} · 진행 DB: {destination}")
    if resume=='unreviewed':
        pending=next((i for i,c in enumerate(_active.cases) if
                      (_active.store.get(c['case_id']) or {}).get('status','unreviewed') in
                      ('unreviewed','needs_axis_review','edited')),None)
        if pending is not None and pending!=_active.index: _active.load(pending)
    return _active
