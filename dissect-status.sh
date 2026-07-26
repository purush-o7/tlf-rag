#!/bin/bash
# Live status of the Phase-2 dissection for the 10 new gap-fill books.
# Usage:  bash books/dissect-status.sh        (one-shot)
#         watch -n 20 bash books/dissect-status.sh   (auto-refresh)
cd "$(dirname "$0")" || exit 1

if pgrep -f "pipeline.cli dissect" >/dev/null; then
  echo "Status: RUNNING ($(pgrep -f 'pipeline.cli dissect' | wc -l | tr -d ' ') procs)"
else
  echo "Status: STOPPED"
fi

.venv/bin/python - <<'PY'
import json, glob, os
from pipeline.dissect.run import _source_dir, _passage_tasks
books = ['schwager','mcmillan','passarelli','sinclair','lien',
         'trivedi','kumar','kleinman','soros','shiller',
         # India official (free NSE/SEBI)
         'nse-nifty-banknifty','sebi-securities','sebi-2024-index','nse-2024-fo',
         # reprocessed
         'grimes','schabacker','zweig']
tot_u = tot_done = tot_all = 0
print(f"  {'book':40} {'units':>6}   {'passages':>13}   {'%':>4}")
for b in books:
    ds = [d for d in glob.glob('processed/'+b+'*') if 'EXCERPT' not in d]
    if not ds:
        print(f"  {b:40} {'--':>6}   {'(missing)':>13}"); continue
    d = ds[0]
    done = len(glob.glob(d + '/units/*.json'))
    n = sum(len(json.load(open(f)).get('units', [])) for f in glob.glob(d + '/units/*.json'))
    src = _source_dir(d)
    total = len(_passage_tasks(src)) if src else 0
    tot_u += n; tot_done += done; tot_all += total
    pct = f"{100*done/total:.0f}%" if total else "-"
    print(f"  {os.path.basename(d)[:40]:40} {n:6}   {done:5}/{total:<7} {pct:>4}")
rem = tot_all - tot_done
print(f"  {'-'*70}")
opct = f"{100*tot_done/tot_all:.1f}%" if tot_all else "-"
print(f"  TOTAL: {tot_u} units  |  passages {tot_done}/{tot_all} done "
      f"({rem} left)  |  {opct} complete")
PY

sl=$(grep -icE "session limit|hit your" processed/_dissect_newbooks.log 2>/dev/null)
echo "Session-limit stops: ${sl:-0}"
last=$(ls -t processed/{schwager,mcmillan,passarelli,sinclair,lien,trivedi,kumar,kleinman,soros,shiller}*/units/*.json 2>/dev/null | head -1)
[ -n "$last" ] && echo "Last unit: $(stat -f '%Sm' -t '%H:%M:%S' "$last")  $(basename "$(dirname "$(dirname "$last")")")"
echo "If STOPPED before 100%, resume with the same dissect command (cached passages skip)."
