#!/bin/bash
# P5 retry loop (2026-12-03): GPU5 has an intermittent out-of-namespace holder;
# probe allocatability first, then run the audit pipeline; bounded retries.
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
UUID=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745
for i in $(seq 1 12); do
    TS=$(date -u +%FT%TZ)
    OK=$(CUDA_VISIBLE_DEVICES=$UUID $PY -c "
import torch
free, total = torch.cuda.mem_get_info(0)
a = torch.empty(2<<30, dtype=torch.uint8, device=0)
del a
print(int(free > (6<<30)))
" 2>/dev/null)
    echo "[$TS] attempt $i alloc-probe ok=$OK"
    if [ "$OK" = "1" ]; then
        bash /home/lurui/workspace/R4Det/tools/p5_prenms_audit_20261203.sh
        RC=$?
        echo "[$(date -u +%FT%TZ)] pipeline exit=$RC"
        [ $RC -eq 0 ] && exit 0
    fi
    sleep 300
done
echo "[$(date -u +%FT%TZ)] retries exhausted"; exit 1
