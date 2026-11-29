"""Read-only integrity check for exported native and Genesis checkpoint files.

File integrity does not establish physical validity or automatic resumption of a
Python call stack. Those require the trajectory audits and explicit stage choice.
"""
from pathlib import Path
import argparse,hashlib,json
from datetime import datetime,timezone

def check(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    failures=[];total=0
    for item in manifest['files']:
        path=folder/item['path']
        if not path.is_file():failures.append(dict(path=item['path'],reason='missing'));continue
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        if path.stat().st_size!=item['bytes'] or digest.hexdigest()!=item['sha256']:
            failures.append(dict(path=item['path'],reason='size_or_hash_mismatch'))
        total+=path.stat().st_size
    return dict(path=str(folder.resolve()),all_manifest_files_match=not failures,
                manifest_file_count=len(manifest['files']),payload_bytes=total,failures=failures)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();reports=[check(folder) for folder in a.checkpoints]
    result=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
        all_pass=all(r['all_manifest_files_match'] for r in reports),checkpoints=reports,
        scope='Saved-file completeness and SHA256 only; see physical audits and resume validation separately.')
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['all_pass'] else 2)
