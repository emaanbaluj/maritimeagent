"""Replay five development penalty cases under audited official behaviour and a
separate counterfactual queue repair. Run once; preserves original screen files.
The counterfactual results must never replace official competition results.
"""
from pathlib import Path
import json,subprocess,sys,os
root=Path(__file__).resolve().parents[1]; out=root/'results/bidding-model-investigation';out.mkdir(exist_ok=True)
for variant in ('learned_prices','markup_control','prices'):
 source=root/'results/bidding-model-screen'/variant
 for i,r in enumerate(json.loads((source/'results.json').read_text())):
  if not r['metrics']['penalty']:continue
  for repair in (False,True):
   folder=out/f'{variant}-{i}-{"counterfactual" if repair else "audit"}'
   folder.mkdir(exist_ok=True)
   if (folder/'result.json').exists():
    print(folder.name,'already completed; preserving replay',flush=True)
    continue
   req=json.loads((source/f'case-{i:04d}'/'request.json').read_text());(folder/'request.json').write_text(json.dumps(req))
   script=root/'evaluation'/('diagnose_queue_repaired.py' if repair else 'diagnose_queue.py')
   with (folder/'stdout.log').open('w') as stdout,(folder/'stderr.log').open('w') as stderr:
    subprocess.run([sys.executable,str(script),'--request',str(folder/'request.json'),'--result',str(folder/'result.json')],cwd=folder,env=dict(os.environ,PYTHONHASHSEED=str(req['case']['seed'])),stdout=stdout,stderr=stderr,timeout=300,check=True)
   m=json.loads((folder/'result.json').read_text());q=json.loads((folder/'queue_removal_audit.json').read_text());print(folder.name,'penalty',m['penalty'],'mismatches',len(q),'income',m['income'],flush=True)
