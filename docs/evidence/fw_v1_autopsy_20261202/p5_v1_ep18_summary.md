# Safe pre-NMS audit v2

diagnostic candidate coverage; NOT official AP/moderate recall; no one-to-one matching

Frames: 2040; source: None

|class|GT|raw geom|topK geom|score geom|NMS geom|final geom|
|---|---:|---:|---:|---:|---:|---:|
|Pedestrian|999|98.9990%|60.6607%|60.6607%|60.3604%|59.9600%|
|Cyclist|2153|99.8142%|83.1398%|83.1398%|83.0005%|82.5824%|
|Car|4361|92.4329%|79.0874%|79.0874%|73.4465%|71.6349%|
|Truck|1404|66.0969%|49.9288%|49.9288%|45.1567%|44.5869%|

No training epochs: window mean and all-epoch AP peak are N/A.
Mixed thresholds: Ped/Cyc .25; Car/Truck .5. Not official moderate recall.
Full per-frame/per-class/range/eligibility/numerical receipts: report.json.
