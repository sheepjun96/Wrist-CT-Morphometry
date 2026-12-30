"""Two independent measurement rounds, selected before opening a review Store.

Round 1 retains the existing SQLite/history. Removing its completed CSV triggers
round 2 in a new SQLite/cache/markups folder. Earlier manual choices never seed
round 2. Missing an incomplete CSV restores/resumes that same round instead.
Explicit number=1/2 reopens that round's own CSV and database for corrections.
"""
import json
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

LEGACY_CSV = 'UV_RH_판독결과.csv'
DATABASE = 'UV_RH_진행상태.sqlite3'
STATE = 'measurement_sessions.json'
FINAL_STATUSES = {'passed', 'held', 'failed'}


def csv_name(number):
    return f'UV_RH_판독결과({number}회측정).csv'


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def status_by_id(database):
    database = Path(database)
    if not database.is_file():
        return {}
    db = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        exists = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='reviews'").fetchone()
        return dict(db.execute('SELECT case_id,status FROM reviews')) if exists else {}
    finally:
        db.close()


def initialize(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / STATE
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    legacy, first = root / LEGACY_CSV, root / csv_name(1)
    if legacy.is_file() and first.exists():
        raise ValueError('기존 CSV와 1회 CSV가 모두 있습니다. 덮어쓰지 않았습니다: ' + str(root))
    if legacy.is_file():
        legacy.rename(first)
    state = dict(version=1, active_round=1, initialized_at=datetime.now(timezone.utc).isoformat(),
                 rounds={'1': dict(folder='.', csv=csv_name(1), csv_initialized=first.is_file())})
    atomic_json(path, state)
    return state


def choose(root, cases, number=None):
    root = Path(root)
    state = initialize(root)
    explicit=number is not None
    number = int(state['active_round'] if number is None else number)
    if number not in (1, 2):
        raise ValueError('Only measurement rounds 1 and 2 are configured')
    changed = False
    if explicit:
        spec=state['rounds'].setdefault(str(number),dict(folder='.' if number==1 else 'round_2',csv=csv_name(number),csv_initialized=False))
        state['active_round']=number
        atomic_json(root / STATE,state)
    if not explicit and number == 1 and not (root / csv_name(1)).is_file():
        statuses = status_by_id(root / DATABASE)
        complete = bool(cases) and all(statuses.get(c['case_id']) in FINAL_STATUSES for c in cases)
        if complete and state['rounds']['1'].get('csv_initialized'):
            destination = root / 'round_2'
            if (destination / DATABASE).exists() or (root / csv_name(2)).exists():
                raise ValueError('기존 2회 저장소가 발견되어 덮어쓰지 않았습니다: ' + str(destination))
            number = 2
            state['active_round'] = 2
            state['rounds']['2'] = dict(folder='round_2', csv=csv_name(2), csv_initialized=False,
                                        started_at=datetime.now(timezone.utc).isoformat())
            changed = True
            print('[UV/RH] 1회 CSV 이동 확인: 독립적인 2회 측정을 첫 사례부터 시작합니다.')
        elif not complete:
            print('[UV/RH] 1회 판독이 아직 완료되지 않았습니다. 기존 진행 상태로 이어서 측정합니다.')
    spec = state['rounds'][str(number)]
    folder = root / spec['folder']
    folder.mkdir(parents=True, exist_ok=True)
    if changed:
        atomic_json(root / STATE, state)
    return dict(root=root, folder=folder, csv_path=root / spec['csv'], number=number,
                new_round=changed, expected_cases=len(cases))


def mark_exported(session):
    root = session['root']
    path = root / STATE
    state = json.loads(path.read_text(encoding='utf-8'))
    spec=state['rounds'][str(session['number'])]
    spec['csv_initialized'] = bool(spec.get('csv_initialized') or session['csv_path'].is_file())
    state['rounds'][str(session['number'])]['expected_cases'] = session['expected_cases']
    atomic_json(path, state)


def close_for_restart(controller):
    if controller is None or controller.closed:
        return
    # Persist a pending draft to its own SQLite, but never recreate a CSV that
    # the reviewer just moved out to request the next independent round.
    # Store.export itself protects deliberately removed CSVs. Export a pending
    # draft when the selected CSV still exists, so restart can restore it.
    controller.close()
