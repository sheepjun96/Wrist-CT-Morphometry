"""Editable selected Markups with per-bone ray/triangle constraints and drafts."""
import copy
import numpy as np
import vtk
import uvrh5_scene as scene
from uvrh5_surface import Surface,transform_point,display_ray


class SurfaceEditing:
    def init_surface_editing(self):
        self.surface_locks={}; self._snapping=False; self._drag_key=None; self._drag_view=None
        self._active_mouse_view=None; self._dirty_points=False; self._draft_timer=None; self._redetecting=False

    def setup_surface_editing(self):
        self.surface_locks={k:Surface(poly) for k,poly in self.geometry.items()}
        if self._draft_timer is None:
            self._draft_timer=self.qt.QTimer(self.dock); self._draft_timer.setSingleShot(True); self._draft_timer.setInterval(450)
            self._draft_timer.timeout.connect(self.flush_point_draft)
        for (key,index),node in self.bank_markers.items():
            for event,callback in [
                (self.slicer.vtkMRMLMarkupsNode.PointModifiedEvent,lambda caller,event,k=key,i=index:self.point_modified(k,i)),
                (self.slicer.vtkMRMLMarkupsNode.PointStartInteractionEvent,lambda caller,event,k=key:self.drag_started(k)),
                (self.slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,lambda caller,event:self.drag_ended())]:
                self.observers.append((node,node.AddObserver(event,callback,10.)))
            # Unconstrained Slicer placement is immediately corrected by the
            # target-bone observer, so visible overlay planes cannot catch it.
            node.GetDisplayNode().SetSnapMode(self.slicer.vtkMRMLMarkupsDisplayNode.SnapModeUnconstrained)
        manager=self.slicer.app.layoutManager()
        views=[manager.threeDWidget(i).threeDView() for i in range(manager.threeDViewCount)]
        for view in views:
            interactor=view.renderWindow().GetInteractor()
            for event in (vtk.vtkCommand.LeftButtonPressEvent,vtk.vtkCommand.MouseMoveEvent):
                self.observers.append((interactor,interactor.AddObserver(event,lambda caller,event,v=view:self.capture_mouse_view(v),100.)))
        for name in manager.sliceViewNames():
            interactor=manager.sliceWidget(name).sliceView().renderWindow().GetInteractor()
            for event in (vtk.vtkCommand.LeftButtonPressEvent,vtk.vtkCommand.MouseMoveEvent):
                self.observers.append((interactor,interactor.AddObserver(event,lambda caller,event:self.capture_mouse_view(None),100.)))
        self.update_edit_locks()

    def capture_mouse_view(self,view):
        self._active_mouse_view=view

    def drag_started(self,key):
        self._drag_key=key; self._drag_view=self._active_mouse_view

    def drag_ended(self):
        self._drag_key=None; self._drag_view=None; self.flush_point_draft(force=True)

    def update_edit_locks(self,*args):
        if not self.state or 'options' not in self.state: return
        self._snapping=True
        try:
            for (key,index),node in self.bank_markers.items():
                selected=index==self.state['selected_indices'].get(key,0)
                node.SetLocked(not (selected and bool(self.surface_edit.checked)))
                target=self.models.get('ulna' if key=='U' else 'radius')
                if target: node.SetNthControlPointAssociatedNodeID(0,target.GetID())
        finally: self._snapping=False

    def point_modified(self,key,index):
        if self._snapping or self._restoring or self.loading or self.closed or self._redetecting: return
        if index!=self.state.get('selected_indices',{}).get(key,0): return
        node=self.bank_markers[(key,index)]; raw=np.zeros(3); node.GetNthControlPointPosition(0,raw)
        option=self.state['options'][key][index]; previous=np.asarray(option['point'],float)
        if np.linalg.norm(raw-previous)<1e-8: return
        bone='ulna' if key=='U' else 'radius'; surface=self.surface_locks[bone]
        method='closest_triangle_point'
        if self._drag_key==key and self._drag_view is not None:
            renderer=self._drag_view.renderWindow().GetRenderers().GetFirstRenderer()
            x,y=self._drag_view.renderWindow().GetInteractor().GetEventPosition()
            world_start,world_end=display_ray(renderer,x,y)
            inv=np.linalg.inv(scene.matrix_world(self.models[bone]))
            hit=surface.ray(transform_point(inv,world_start),transform_point(inv,world_end))
            # Outside the target silhouette: retain last surface position.
            proposed=previous if hit is None else hit; method='target_bone_mouse_ray' if hit is not None else 'outside_target_surface_hold'
        else: proposed=raw
        snapped,details=surface.closest(proposed)
        self._snapping=True
        try: node.SetNthControlPointPosition(0,*map(float,snapped))
        finally: self._snapping=False
        if np.linalg.norm(snapped-previous)<1e-8: return
        if 'automatic_candidate' not in option: option['automatic_candidate']=copy.deepcopy(option)
        option.update(point=snapped.tolist(),manual_surface_edit=True,method='manual_surface_drag',quality='reviewer_positioned_surface_candidate',
                      surface_bone=bone,surface_constraint_method=method,objective='reviewer-selected point on the specified bone triangle surface',**details)
        option.pop('vertex_id',None); option['roi_vertex_ids']=[]
        option['title']='수동 수정 · '+('기본점' if index==0 else f'예비 {index}')
        self.state['candidates'][key]=option
        self.option_boxes[key].setItemText(index,('기본' if index==0 else f'예비 {index}')+' · 수동 수정')
        patch=self.patches.pop(key,None)
        if patch and patch.GetScene(): self.slicer.mrmlScene.RemoveNode(patch)
        self.confirmations[key].setChecked(False); self.problem_widgets[key][0].setChecked(False)
        self.record=None; self._dirty_points=True
        self.refresh_overlays(); self.update_status(); self._draft_timer.start()

    def flush_point_draft(self,force=False):
        if not self._dirty_points or self.closed or self._redetecting: return
        if (self.loading or self._drag_key is not None) and not force: return
        if self._draft_timer: self._draft_timer.stop()
        record=self._review_record()
        self.store.save_draft(self.case,record); self._dirty_points=False
        self.update_status()

    def stop_surface_editing(self):
        if self._draft_timer: self._draft_timer.stop()
        self.surface_locks={}; self._drag_key=None; self._drag_view=None; self._active_mouse_view=None
