# Safe pre-NMS audit v2

diagnostic candidate coverage; NOT official AP/moderate recall; no one-to-one matching

Frames: 2040; source: None

|class|GT|raw geom|topK geom|score geom|NMS geom|final geom|
|---|---:|---:|---:|---:|---:|---:|
|Pedestrian|999|99.1992%|45.4454%|45.4454%|44.8448%|44.4444%|
|Cyclist|2153|99.7213%|71.2030%|71.2030%|70.3669%|69.6238%|
|Car|4361|91.4698%|78.5370%|78.5370%|76.1981%|75.4185%|
|Truck|1404|64.3875%|51.2821%|51.2821%|47.9345%|47.7208%|

No training epochs: window mean and all-epoch AP peak are N/A.
Mixed thresholds: Ped/Cyc .25; Car/Truck .5. Not official moderate recall.
Full per-frame/per-class/range/eligibility/numerical receipts: report.json.
