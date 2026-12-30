"""Transactional reviews, append-only history and round-specific atomic CSVs."""
import csv
import json
import os
from pathlib import Path
import sqlite3
import shutil
from datetime import datetime,timezone,timedelta

from uvrh5_geometry import measure

from uvrh5_exports import COLS,compact_row,write_markups
from uvrh5_axis_policy import migrate_reviews
from uvrh5_csv_restore import read_snapshot,overlay_record,digest



class Store:
    def __init__(self,folder,cases,csv_path=None):
        self.folder=Path(folder); self.folder.mkdir(parents=True,exist_ok=True); self.cases=cases
        self.csv_path=Path(csv_path) if csv_path is not None else self.folder/'UV_RH_판독결과.csv'
        self.protect_removed_csv=csv_path is not None
        self.csv_seen=self.csv_path.is_file()
        self.csv_fields,self.csv_rows=read_snapshot(self.csv_path,cases) if self.csv_seen else (list(COLS),{})
        self.csv_digest=digest(self.csv_path) if self.csv_seen else None
        self.dirty_cases=set(); self.csv_backed_up=False
        self.db=sqlite3.connect(str(self.folder/'UV_RH_진행상태.sqlite3'))
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('CREATE TABLE IF NOT EXISTS reviews(case_id TEXT PRIMARY KEY,status TEXT NOT NULL,UV REAL,RH REAL,record TEXT NOT NULL); CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,case_id TEXT NOT NULL,time TEXT NOT NULL,status TEXT NOT NULL,record TEXT NOT NULL); CREATE TABLE IF NOT EXISTS meta(name TEXT PRIMARY KEY,value TEXT NOT NULL);')
        self.db.commit(); self.export_error=None
        self.axis_policy_migrated=migrate_reviews(self.db)

    def get(self,case_id):
        row=self.db.execute('SELECT record FROM reviews WHERE case_id=?',(case_id,)).fetchone()
        record=json.loads(row[0]) if row else None
        if case_id in self.csv_rows and case_id not in self.dirty_cases:
            case=next(c for c in self.cases if c['case_id']==case_id)
            return overlay_record(case,record,self.csv_rows[case_id],self.csv_path)
        return record

    def review_statuses(self):
        statuses=dict(self.db.execute('SELECT case_id,status FROM reviews'))
        statuses.update({key:row['review_status'] for key,row in self.csv_rows.items() if key not in self.dirty_cases})
        return statuses

    def meta(self,name,default=None):
        row=self.db.execute('SELECT value FROM meta WHERE name=?',(name,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self,name,value):
        with self.db: self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(name,json.dumps(value)))

    def save(self,case,record,status):
        if status not in ('passed','held','failed'): raise ValueError('Invalid review status')
        payload=json.loads(json.dumps(record,ensure_ascii=False,allow_nan=False))
        payload.update(case_id=case['case_id'],status=status,reviewed_at=datetime.now(timezone(timedelta(hours=9))).isoformat())
        payload['UV_mm']=None; payload['RH_mm']=None
        if status=='passed':
            required=('U','R','S','axis')
            if not all(payload.get('confirmed',{}).get(k) for k in required): raise ValueError('U·R·S·장축을 모두 확인하거나, 부적절한 항목에 실패를 체크하세요.')
            if payload.get('problems'): raise ValueError('Cannot pass with selected failed items')
            if not payload.get('world_axis'): raise ValueError('A finite anatomical-axis proposal is required')
            p=payload['world_points']; payload.update(measure(p['U'],p['R'],p['S'],payload['world_axis']))
        else:
            if not payload.get('problems'): raise ValueError('Select at least one failed item and its reason')
            for name,value in payload['problems'].items():
                payload.setdefault('confirmed',{})[name]=False
                if not value.get('reason'): raise ValueError('Missing item reason: '+name)
                if value['reason']=='기타' and not value.get('detail','').strip(): raise ValueError('Other requires explanation: '+name)
        serialized=json.dumps(payload,ensure_ascii=False,allow_nan=False)
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?)',(case['case_id'],status,payload['UV_mm'],payload['RH_mm'],serialized))
            self.db.execute('INSERT INTO events(case_id,time,status,record) VALUES(?,?,?,?)',(case['case_id'],payload['reviewed_at'],status,serialized))
            self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('last_case_id',json.dumps(case['case_id'])))
        self.dirty_cases.add(case['case_id'])
        try: self.export()
        except OSError as exc: self.export_error=str(exc)
        return payload

    def save_draft(self,case,record):
        payload=json.loads(json.dumps(record,ensure_ascii=False,allow_nan=False))
        payload.update(case_id=case['case_id'],status='edited',UV_mm=None,RH_mm=None,confirmed={},
                       reviewed_at=datetime.now(timezone(timedelta(hours=9))).isoformat())
        raw=json.dumps(payload,ensure_ascii=False,allow_nan=False)
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?)',(case['case_id'],'edited',None,None,raw))
            self.db.execute('INSERT INTO events(case_id,time,status,record) VALUES(?,?,?,?)',(case['case_id'],payload['reviewed_at'],'point_edit_draft',raw))
            self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('last_case_id',json.dumps(case['case_id'])))
        self.dirty_cases.add(case['case_id'])
        try: self.export()
        except OSError as exc: self.export_error=str(exc)
        return payload

    def export(self):
        if self.protect_removed_csv and self.csv_seen and not self.csv_path.is_file():
            # Keep the reviewer's moved CSV absent until the next launcher can
            # select round 2. SQLite still records any pending draft safely.
            return
        ids={case['case_id'] for case in self.cases}
        if self.csv_path.is_file() and not self.dirty_cases and ids.issubset(self.csv_rows): return
        if self.csv_path.is_file() and self.csv_digest is not None and digest(self.csv_path)!=self.csv_digest:
            raise OSError('선택한 CSV가 외부에서 변경되었습니다. 덮어쓰지 않았습니다. 재실행하여 해당 회차를 다시 여십시오.')
        if self.csv_path.is_file() and not self.csv_backed_up:
            backup=self.folder/'csv_backups'; backup.mkdir(exist_ok=True)
            shutil.copy2(self.csv_path,backup/(self.csv_path.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv'))
            self.csv_backed_up=True
        rows=[]; lookup={case['case_id']:case for case in self.cases}
        order=list(self.csv_rows)+[c['case_id'] for c in self.cases if c['case_id'] not in self.csv_rows]
        for key in order:
            case=lookup[key]
            if key in self.csv_rows and key not in self.dirty_cases: row=dict(self.csv_rows[key])
            else:
                record=self.get(key) or {}
                row={**self.csv_rows.get(key,{}),**compact_row(case,record)}
                write_markups(self.folder/'markups',case,record)
            rows.append(row)
        target=self.csv_path; target.parent.mkdir(parents=True,exist_ok=True); temporary=target.with_suffix('.csv.tmp')
        with temporary.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=self.csv_fields); writer.writeheader(); writer.writerows(rows)
        os.replace(temporary,target); self.export_error=None; self.csv_seen=True
        self.csv_digest=digest(target); self.csv_rows={r['case_id']:r for r in rows}; self.dirty_cases.clear()

    def close(self):
        self.db.close()
