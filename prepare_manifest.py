"""Build a local viewer manifest from explicit, pseudonymous case mappings.

Run build() inside 3D Slicer. Input segmentation and measurement meshes are
provided by the user; this utility does not segment or regenerate surfaces.
"""
from datetime import datetime,timezone
import hashlib,json
import re
from pathlib import Path

import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(specification_path,output_path):
    import slicer,vtk
    import uvrh5_geometry as geometry
    if not hasattr(slicer,'mrmlScene'):raise RuntimeError('Run inside 3D Slicer.')
    specification_path=Path(specification_path).resolve()
    spec=json.loads(specification_path.read_text(encoding='utf-8'))
    schema=spec['label_schema'];carpal_ids=list(map(int,spec['carpal_label_values']))
    if not all(name in schema for name in ('Radius','Ulna')) or int(schema['Radius'])==int(schema['Ulna']):
        raise ValueError('Specify distinct Radius and Ulna label values.')
    if not carpal_ids or set(carpal_ids)&{int(schema['Radius']),int(schema['Ulna'])}:
        raise ValueError('Provide separate carpal labels for distal-direction estimation.')
    cases=[];seen=set()
    for entry in spec['cases']:
        key=str(entry['case_id'])
        if not re.fullmatch(r'[A-Za-z0-9_-]+',key):raise ValueError('Use letters, digits, underscores or hyphens in case_id.')
        if key in seen:raise ValueError('Duplicate case_id: '+key)
        seen.add(key)
        subject=str(entry['subject_id'])
        if not subject or entry['side'] not in ('L','R') or int(entry['position'])<1:
            raise ValueError('A pseudonymous subject_id, side L/R and positive position are required.')
        resolve=lambda value:(specification_path.parent/Path(value)).resolve(strict=True)
        image=resolve(entry['image_path']);label=resolve(entry['label_path'])
        paths={name:resolve(entry['mesh_paths'][name]) for name in ('radius','ulna')}
        meshes={name:geometry.read_mesh(path) for name,path in paths.items()}
        owned=[]
        try:
            image_node=slicer.util.loadVolume(str(image));owned.append(image_node)
            label_node=slicer.util.loadLabelVolume(str(label));owned.append(label_node)
            def affine(node):
                matrix=vtk.vtkMatrix4x4();node.GetIJKToRASMatrix(matrix)
                return np.array([[matrix.GetElement(i,j) for j in range(4)]for i in range(4)])
            label_affine=affine(label_node)
            array=slicer.util.arrayFromVolume(label_node).transpose(2,1,0)
            if image_node.GetImageData().GetDimensions()!=label_node.GetImageData().GetDimensions() or not np.allclose(affine(image_node),label_affine,atol=1e-4):
                raise ValueError('CT and segmentation must share the same physical image grid: '+key)
            for name in ('Radius','Ulna'):
                if not np.any(array==int(schema[name])):raise ValueError('Missing bone label: '+name)
            indices=np.argwhere(np.isin(array,carpal_ids))
            if not len(indices):raise ValueError('No configured carpal voxels: '+key)
            centre=label_affine[:3,:3]@indices.mean(axis=0)+label_affine[:3,3]
            for name,mesh in meshes.items():
                ijk=(geometry.points(mesh)-label_affine[:3,3])@np.linalg.inv(label_affine[:3,:3]).T
                if np.any(ijk < -1.01) or np.any(ijk > np.asarray(array.shape)+.01):
                    raise ValueError('Mesh extends outside the image grid; check RAS coordinates: '+name)
            cases.append(dict(case_id=key,study_id=subject,patient=subject,side=entry['side'],
                              position=int(entry['position']),condition=str(entry.get('condition','unspecified')),
                              input_errors=[],input_warnings=[],study_id_column='subject_id',
                              image_path=str(image),label_path=str(label),image_sha256=sha(image),label_sha256=sha(label),
                              label_affine_RAS=label_affine.tolist(),label_shape=list(array.shape),label_units='mm',
                              mesh_paths={name:str(p) for name,p in paths.items()},
                              mesh_hashes={name:geometry.mesh_hash(mesh) for name,mesh in meshes.items()},
                              carpal_centre_RAS=centre.tolist(),ct_label_header_match=True,
                              coordinate_policy='Native physical RAS millimetres; apply shared scene transforms once'))
        finally:
            for node in reversed(owned):
                refs=[node.GetStorageNode(),node.GetDisplayNode()]
                slicer.mrmlScene.RemoveNode(node)
                for ref in refs:
                    if ref and ref.GetScene():slicer.mrmlScene.RemoveNode(ref)
    if not cases:raise ValueError('At least one case is required.')
    document=dict(version='public-inputs-1',created_utc=datetime.now(timezone.utc).isoformat(),
                  study_id_column='subject_id',label_schema=schema,
                  audit=dict(patients=len({c['patient'] for c in cases}),expected_cases=len(cases),
                             missing_or_unreadable_cases=[],reused_mesh_cases=len(cases)),cases=cases)
    destination=Path(output_path).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding='utf-8')
    return str(destination)
