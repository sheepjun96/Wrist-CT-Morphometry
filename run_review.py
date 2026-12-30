"""Run this file from the 3D Slicer Python console."""
from pathlib import Path
import sys


def launch(repo_dir,manifest=None,output=None):
    repo_dir=Path(repo_dir).resolve()
    if str(repo_dir) not in sys.path:sys.path.insert(0,str(repo_dir))
    previous=sys.modules.get('uvrh5_slicer')
    if previous and getattr(previous,'_active',None) and not previous._active.closed:
        previous._active.close()
    for name in list(sys.modules):
        if name.startswith('uvrh5_'):del sys.modules[name]
    import uvrh5_slicer
    return uvrh5_slicer.start(manifest=Path(manifest or repo_dir/'input_manifest.json'),
                              output=Path(output or repo_dir/'results'),manage_sessions=True,
                              import_previous=False)


if __name__=='__main__':
    source=globals().get('__file__')
    if not source:
        raise RuntimeError('Use runpy.run_path as shown in README.md to locate this file.')
    uvrh=launch(Path(source).parent)
