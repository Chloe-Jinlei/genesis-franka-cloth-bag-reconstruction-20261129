"""Run one deadline-bounded trial while allowing the chat to receive new input."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
arguments=sys.argv[1:]
if '--output' not in arguments or '--deadline-utc' not in arguments:
    raise SystemExit('Explicit --output and --deadline-utc are required')
out=Path(arguments[arguments.index('--output')+1])
if not out.is_absolute():out=root/out
if out.exists():raise SystemExit('Refusing to overwrite an existing trial')
out.mkdir(parents=True)
command=[str(root/'.venv/bin/python'),str(root/'controller.py'),*arguments]
env=dict(os.environ,PYOPENGL_PLATFORM='egl')
with out.with_suffix('.log').open('wb') as log:
    process=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
metadata={'pid':process.pid,'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'command':command,'cwd':str(root),'log':str(out.with_suffix('.log')),
          'deadline_is_enforced_by_controller':True}
(out/'launcher.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata))
