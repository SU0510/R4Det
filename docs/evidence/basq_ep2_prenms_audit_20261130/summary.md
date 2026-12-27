# Safe pre-NMS audit v2

diagnostic candidate coverage; NOT official AP/moderate recall; no one-to-one matching

Frames: 2040; source: None

|class|GT|raw geom|topK geom|score geom|NMS geom|final geom|
|---|---:|---:|---:|---:|---:|---:|
|Pedestrian|999|98.9990%|37.9379%|37.9379%|37.7377%|37.7377%|
|Cyclist|2153|99.3497%|53.3209%|53.3209%|52.6242%|52.6242%|
|Car|4361|89.4520%|76.9090%|76.9090%|73.4923%|73.1484%|
|Truck|1404|53.5613%|44.0171%|44.0171%|39.1026%|39.1026%|

No training epochs: window mean and all-epoch AP peak are N/A.
Mixed thresholds: Ped/Cyc .25; Car/Truck .5. Not official moderate recall.
Full per-frame/per-class/range/eligibility/numerical receipts: report.json.
