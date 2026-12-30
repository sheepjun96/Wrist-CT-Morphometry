"""Target-bone triangle surface constraints in native measurement RAS mm."""
import numpy as np
import vtk


class Surface:
    def __init__(self,poly):
        self.poly=poly
        self.locator=vtk.vtkStaticCellLocator(); self.locator.SetDataSet(poly); self.locator.BuildLocator()
        self.tree=vtk.vtkOBBTree(); self.tree.SetDataSet(poly); self.tree.BuildLocator()

    def closest(self,point):
        q=[0.,0.,0.]; cell=vtk.reference(0); sub=vtk.reference(0); distance2=vtk.reference(0.)
        self.locator.FindClosestPoint(point,q,cell,sub,distance2)
        return np.asarray(q),dict(surface_cell_id=int(cell),distance_before_snap_mm=float(np.sqrt(max(0.,float(distance2)))))

    def ray(self,start,end):
        hits=vtk.vtkPoints(); ids=vtk.vtkIdList()
        self.tree.IntersectWithLine(start,end,hits,ids)
        if not hits.GetNumberOfPoints(): return None
        points=np.array([hits.GetPoint(i) for i in range(hits.GetNumberOfPoints())])
        index=int(np.argmin(np.linalg.norm(points-np.asarray(start),axis=1)))
        return self.closest(points[index])[0]


def transform_point(matrix,point):
    p=np.asarray(matrix)@np.r_[point,1.]
    return p[:3]/p[3]


def display_ray(renderer,x,y):
    points=[]
    for depth in (0.,1.):
        renderer.SetDisplayPoint(float(x),float(y),depth); renderer.DisplayToWorld()
        p=np.asarray(renderer.GetWorldPoint()); points.append(p[:3]/p[3])
    return points
