"""Local case repository; no Streamlit dependency."""
import json
import hashlib
import os
import tempfile
from pathlib import Path
import numpy as np
from modules.evidence import UPLOAD_DIR, BASE_DIR, calculate_file_hash


def get_evidence(case_id):
    if not isinstance(case_id, str) or not case_id.startswith('PT-') or Path(case_id).name != case_id or '/' in case_id or '\\' in case_id:
        raise ValueError('Invalid evidence ID')
    folder = (UPLOAD_DIR / case_id).resolve()
    if folder.parent != UPLOAD_DIR.resolve():
        raise ValueError('Invalid evidence folder')
    record = json.loads((folder / 'evidence.json').read_text(encoding='utf-8'))
    if record['evidence_id'] != case_id:
        raise ValueError('Evidence ID mismatch')
    suffix = Path(record['original_filename']).suffix.lower()
    if suffix not in {'.mp4','.mov','.avi','.mkv'}:
        raise ValueError('Unsupported evidence format')
    path = (folder / ('original' + suffix)).resolve()
    if path.parent != folder or not path.is_file():
        raise ValueError('Original evidence missing or invalid')
    record['stored_path'] = str(path)
    return record


def list_evidence():
    records = []
    for folder in UPLOAD_DIR.glob('PT-*'):
        try:
            records.append(get_evidence(folder.name))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(records, key=lambda r:r.get('registered_at_utc',''), reverse=True)


def verify_evidence(record):
    if calculate_file_hash(record['stored_path']) != record['sha256']:
        raise ValueError('SHA-256 verification failed. Analysis blocked.')
    return True


def find_duplicate(digest):
    for record in list_evidence():
        if record['sha256'] == digest:
            try:
                verify_evidence(record)
                return record
            except (OSError, ValueError):
                continue
    return None


def result_path(case_id):
    get_evidence(case_id)
    return BASE_DIR / 'outputs' / case_id / 'visual' / 'latest.npz'


def save_visual(record, result, n, research):
    verify_evidence(record)
    path = result_path(record['evidence_id'])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k:v for k,v in result.items() if k != 'previews'}
    payload.update(evidence_id=record['evidence_id'], sha256=record['sha256'], video_name=record['original_filename'], registered_at_utc=record['registered_at_utc'], analysis_settings={'sample_count':n,'research':research})
    arrays = {}
    previews = []
    for i,p in enumerate(result['previews']):
        previews.append({k:v for k,v in p.items() if k not in ('image','face')})
        arrays[f'image_{i}'] = np.asarray(p['image'],dtype=np.uint8)
        arrays[f'face_{i}'] = np.asarray(p['face'],dtype=np.uint8)
    payload['previews'] = previews
    fd, tmp = tempfile.mkstemp(dir=path.parent,suffix='.npz')
    os.close(fd)
    try:
        np.savez_compressed(tmp, metadata=np.array(json.dumps(payload)), **arrays)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def load_visual(record):
    verify_evidence(record)
    path = result_path(record['evidence_id'])
    if not path.exists(): return None
    with np.load(path,allow_pickle=False) as archive:
        result = json.loads(str(archive['metadata'].item()))
        if result['evidence_id'] != record['evidence_id'] or result['sha256'] != record['sha256']:
            raise ValueError('Stored result belongs to different evidence')
        for i,p in enumerate(result['previews']):
            p['image'] = archive[f'image_{i}'].copy()
            p['face'] = archive[f'face_{i}'].copy()
    return result
