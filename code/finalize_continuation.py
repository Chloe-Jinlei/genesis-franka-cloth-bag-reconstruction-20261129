"""Archive a stopped continuation; conclusions must already be in result_status.json."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, shutil, tarfile

ROOT=Path(__file__).resolve().parent

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--destination',required=True)
    p.add_argument('--latest',required=True)
    p.add_argument('--branch',required=True)
    args=p.parse_args()
    dest=Path(args.destination);dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'全部实验与检查点.tar.gz'
    if archive.exists():raise RuntimeError('Refusing to overwrite a delivered archive')
    status=json.loads((ROOT/'result_status.json').read_text())
    assert status['simulation_stopped'] is True
    assert status['latest_checkpoint'].startswith(args.latest+'/')
    status.update(saved_at_utc=datetime.now(timezone.utc).isoformat(),delivery_directory=str(dest))
    (ROOT/'result_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
    index={}
    for run in sorted((ROOT/'results').glob('run[0-9][0-9]')):
        path=run/'run_summary.json'
        index[run.name]=json.loads(path.read_text()) if path.exists() else {'summary_missing':True,'artifacts_preserved':True}
    (ROOT/'results/run_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2))
    files=[]
    for base,dirs,names in os.walk(ROOT):
        dirs[:]=sorted(d for d in dirs if d not in {'.venv','__pycache__'})
        for name in sorted(names):
            if name.endswith('.pyc') or name=='saved_files_sha256.json':continue
            files.append(Path(base)/name)
    manifest={str(path.relative_to(ROOT)):{'bytes':path.stat().st_size,'sha256':sha(path)} for path in files}
    manifest_path=ROOT/'saved_files_sha256.json'
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    files.append(manifest_path)
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for path in files:
            tar.add(path,arcname=str(Path(ROOT.name)/path.relative_to(ROOT)),recursive=False)
    print('Archive written; verifying every payload',flush=True)
    verified=0
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            if not member.isfile():continue
            rel=str(Path(member.name).relative_to(ROOT.name))
            if rel=='saved_files_sha256.json':continue
            stream=tar.extractfile(member);digest=hashlib.sha256()
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            assert digest.hexdigest()==manifest[rel]['sha256'],rel
            verified+=1
    assert verified==len(manifest)
    archive_hash=sha(archive)
    (dest/(archive.name+'.sha256')).write_text(archive_hash+'  '+archive.name+'\n')
    for source,name in [
        (args.branch+'/simulation.mp4','有效阶段.mp4'),
        (args.branch+'/final_frame.png','有效阶段末帧.png'),
        (args.latest+'/simulation.mp4','最后一次试验.mp4'),
        ('实验记录.txt','实验记录.txt'),('续跑说明.txt','续跑说明.txt'),
        ('result_status.json','result_status.json'),('交付说明.txt','先读我.txt')]:
        shutil.copy2(ROOT/source,dest/name)
    verification=dict(status='verified',archived_payload_files=verified,
        payload_total_bytes=sum(item['bytes'] for item in manifest.values()),
        archive_bytes=archive.stat().st_size,archive_sha256=archive_hash,
        all_payload_hashes_match=True,verified_at_utc=datetime.now(timezone.utc).isoformat())
    (dest/'归档校验.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
    print(json.dumps(verification,ensure_ascii=False),flush=True)
    print(str(dest),flush=True)

if __name__=='__main__':main()
