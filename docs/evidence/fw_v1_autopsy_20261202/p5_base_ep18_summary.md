# Safe pre-NMS audit v2

diagnostic candidate coverage; NOT official AP/moderate recall; no one-to-one matching

Frames: 2040; source: None

|class|GT|raw geom|topK geom|score geom|NMS geom|final geom|
|---|---:|---:|---:|---:|---:|---:|
|Pedestrian|999|99.0991%|62.4625%|62.4625%|62.0621%|61.8619%|
|Cyclist|2153|99.7213%|80.1208%|80.1208%|79.7956%|79.1454%|
|Car|4361|91.5845%|77.2529%|77.2529%|71.6579%|69.9839%|
|Truck|1404|67.8775%|50.2137%|50.2137%|45.9402%|45.0142%|

No training epochs: window mean and all-epoch AP peak are N/A.
Mixed thresholds: Ped/Cyc .25; Car/Truck .5. Not official moderate recall.
Full per-frame/per-class/range/eligibility/numerical receipts: report.json.
