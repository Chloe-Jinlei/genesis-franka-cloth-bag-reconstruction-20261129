"""Freeze the stopped experiment and verify every archived payload SHA256."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, tarfile
ROOT=Path(__file__).resolve().parent
DEST=Path('/home/chloe/Downloads/Genesis_布袋仿真_20261128')
DEST.mkdir(exist_ok=True)

def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): d.update(block)
    return d.hexdigest()

latest=json.loads((ROOT/'results/run23/run_summary.json').read_text())
status=json.loads((ROOT/'result_status.json').read_text())
status.update(saved_at_utc=datetime.now(timezone.utc).isoformat(),latest_attempt_status=latest,
              latest_checkpoint='results/run23/checkpoints/final_state',
              delivery_directory=str(DEST),simulation_stopped=True)
status['latest_attempt_audit']=json.loads((ROOT/'results/run23/audit_digest.json').read_text())
status['checkpoint_integrity']=json.loads((ROOT/'final_checkpoint_integrity.json').read_text())
(ROOT/'result_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
run_index={}
for p in sorted((ROOT/'results').glob('run[0-9][0-9]')):
    s=p/'run_summary.json'
    run_index[p.name]=json.loads(s.read_text()) if s.exists() else {'summary_missing':True,'artifacts_preserved':True}
(ROOT/'results/run_index.json').write_text(json.dumps(run_index,ensure_ascii=False,indent=2))
final_note='\n最终试验run23：'+latest.get('status','unknown')+'；阶段 '+latest.get('final_stage','unknown')+'；仿真时刻 '+str(latest.get('simulation_seconds'))+' 秒。停止原因：'+str(latest.get('error'))+'。末态保存于results/run23/checkpoints/final_state。推荐稳定起点仍为run21，不将未完成试验当作装袋成功。\n'
with (ROOT/'实验记录.txt').open('a') as f:f.write(final_note)
with (ROOT/'实验记录.txt').open('a') as f:
    f.write('run23最终审计：30.36–30.44秒双指反力衰减至0，熊脱落回桌；袋内比例0。1360个积分步无四面体翻转，本段最小J=0.438763；采样关节、驱动力及桌面间距检查通过，第一条提手仍保持。它是已保存的失败试验，不替换稳定分支。\n')
files=[]
for base,dirs,names in os.walk(ROOT):
    dirs[:]=sorted(d for d in dirs if d not in {'.venv','__pycache__'})
    for name in sorted(names):
        p=Path(base)/name
        if name.endswith('.pyc') or name=='saved_files_sha256.json':continue
        files.append(p)
manifest={str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
manifest_path=ROOT/'saved_files_sha256.json'
manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
files.append(manifest_path)
archive=DEST/'全部实验与检查点.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
    for p in files:tar.add(p,arcname=str(Path(ROOT.name)/p.relative_to(ROOT)),recursive=False)
print('Archive written; verifying payloads',flush=True)
verified=0
with tarfile.open(archive,'r:gz') as tar:
    for member in tar:
        if not member.isfile():continue
        rel=str(Path(member.name).relative_to(ROOT.name))
        if rel=='saved_files_sha256.json':continue
        stream=tar.extractfile(member);d=hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b''):d.update(block)
        assert d.hexdigest()==manifest[rel]['sha256'],rel
        verified+=1
assert verified==len(manifest)
archive_hash=sha(archive)
(DEST/'全部实验与检查点.tar.gz.sha256').write_text(archive_hash+'  '+archive.name+'\n')
for source,name in [
 ('results/best_valid_branch/simulation.mp4','有效阶段_尚未入袋.mp4'),
 ('results/best_valid_branch/final_frame.png','稳定检查点.png'),
 ('results/run23/simulation.mp4','最后一次试验.mp4'),
 ('实验记录.txt','实验记录.txt'),('续跑说明.txt','续跑说明.txt'),('result_status.json','result_status.json')]:
    shutil.copy2(ROOT/source,DEST/name)
(DEST/'先读我.txt').write_text('未完成完整装袋任务。有效进度是抓第一条提手、打开袋口、夹起并保持玩具熊。入袋和第二提手抓取尚未通过。\n\n有效阶段_尚未入袋.mp4展示稳定分支；最后一次试验.mp4是另一个未完成的尝试。\n全部实验与检查点.tar.gz保存全部输入、资产、代码、参数、轨迹、失败试验和物理检查点。\n约9.2GB的Python环境不重复压入归档，仍保留于：'+str(ROOT/'.venv')+'\n原始工作目录：'+str(ROOT)+'\n推荐续跑检查点：results/run21/checkpoints/final_state。细节见续跑说明.txt。\n')
verification={'status':'verified','archived_payload_files':verified,'payload_total_bytes':sum(v['bytes'] for v in manifest.values()),'archive_bytes':archive.stat().st_size,'archive_sha256':archive_hash,'all_payload_hashes_match':True,'verified_at_utc':datetime.now(timezone.utc).isoformat()}
(DEST/'归档校验.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
print(json.dumps(verification,ensure_ascii=False),flush=True)
print(str(DEST),flush=True)
