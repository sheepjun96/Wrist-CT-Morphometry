"""Owned 2D black text overlays, independent of Slicer glyph/text colors.

MRML markups couple selected glyph and label colors. Native labels are hidden;
these camera-tracked renderer actors keep reserve labels readable even when
occluded by the measurement mesh. No user scene nodes are altered.
"""
import vtk
import numpy as np


class BlackLabels:
    def __init__(self,slicer):
        self.slicer=slicer; self.views=[]; self.entries={}; self.busy=False
        manager=slicer.app.layoutManager()
        for i in range(manager.threeDViewCount):
            renderer=manager.threeDWidget(i).threeDView().renderWindow().GetRenderers().GetFirstRenderer()
            item=dict(renderer=renderer,actors={},leaders={}); self.views.append(item)
            item['observer']=renderer.AddObserver(vtk.vtkCommand.StartEvent,self.update)

    def set_entries(self,entries):
        self.entries=entries
        for item in self.views:
            renderer=item['renderer']; actors=item['actors']
            for key in list(actors):
                if key not in entries:
                    renderer.RemoveActor2D(actors.pop(key))
                    renderer.RemoveActor2D(item['leaders'].pop(key))
            for key,entry in entries.items():
                if key not in actors:
                    actor=vtk.vtkTextActor(); actor.SetTextScaleModeToNone(); actor.PickableOff(); renderer.AddActor2D(actor); actors[key]=actor
                    leader=vtk.vtkLeaderActor2D(); leader.SetArrowPlacementToPoint1(); leader.SetLabel(''); leader.PickableOff()
                    leader.GetPositionCoordinate().SetCoordinateSystemToDisplay()
                    leader.GetPosition2Coordinate().SetCoordinateSystemToDisplay(); leader.GetPosition2Coordinate().SetReferenceCoordinate(None)
                    leader.GetProperty().SetColor(0,0,0); leader.GetProperty().SetOpacity(.55)
                    renderer.AddActor2D(leader); item['leaders'][key]=leader
                actor=actors[key]; actor.SetInput(entry['text']); prop=actor.GetTextProperty()
                prop.SetColor(0,0,0); prop.SetOpacity(1.); prop.SetFontFamilyToArial(); prop.SetFontSize(entry.get('font',24))
                prop.SetBold(bool(entry.get('selected',False))); prop.SetBackgroundColor(1,1,1); prop.SetBackgroundOpacity(.75)
        self.update()

    def update(self,*args):
        if self.busy: return
        self.busy=True
        try:
            for item in self.views:
                renderer=item['renderer']; width,height=renderer.GetSize(); rectangles=[]
                for key,entry in self.entries.items():
                    actor=item['actors'][key]; point=np.asarray(entry['point'](),float)
                    renderer.SetWorldPoint(*map(float,point),1.); renderer.WorldToDisplay(); screen=renderer.GetDisplayPoint()
                    actor.SetVisibility(bool(entry.get('visible',True)) and width>0 and height>0 and 0<=screen[2]<=1)
                    leader=item['leaders'][key]; leader.SetVisibility(actor.GetVisibility())
                    if not actor.GetVisibility(): continue
                    font=entry.get('font',24); w=max(34,int(font*.64*len(entry['text']))); h=font+5
                    offset=entry.get('offset',(12,12)); x=int(screen[0]+offset[0]); y=int(screen[1]+offset[1])
                    x=max(2,min(x,max(2,width-w-2))); y=max(2,min(y,max(2,height-h-2)))
                    for attempt in range(20):
                        rectangle=(x,y,x+w,y+h)
                        collision=any(x<r[2]+3 and x+w>r[0]-3 and y<r[3]+3 and y+h>r[1]-3 for r in rectangles)
                        if not collision: break
                        y+=h+4
                        if y+h>height: y=2; x=max(2,min(x+w+8,width-w-2))
                    rectangles.append((x,y,x+w,y+h)); actor.SetDisplayPosition(x,y)
                    leader.SetPosition(screen[0],screen[1]); leader.SetPosition2(max(x,min(screen[0],x+w)),max(y,min(screen[1],y+h)))
        finally: self.busy=False

    def close(self):
        for item in self.views:
            renderer=item['renderer']; renderer.RemoveObserver(item['observer'])
            for actor in item['actors'].values(): renderer.RemoveActor2D(actor)
            for actor in item['leaders'].values(): renderer.RemoveActor2D(actor)
        self.views=[]; self.entries={}
