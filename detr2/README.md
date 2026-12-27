# Vendored Detectron2 / DDETRS tree

This directory is a local, modified Detectron2 tree used by R4Det's 2D instance-segmentation path. It is not a clean upstream checkout.

## Provenance

| Field | Status |
| --- | --- |
| Upstream project | `facebookresearch/detectron2` |
| Declared package version | `0.6` (`detectron2/__init__.py:10`) |
| Upstream base commit | **unverified** |
| Local import commit | not recorded before vendoring |
| Root upstream license file | **missing** |
| Redistribution status | **not cleared** |

`setup.py` identifies FAIR as the package author and points to the Detectron2 repository, but that does not establish which upstream revision was imported or supply its license text. Do not describe this tree as an official or pristine Detectron2 branch.

## Local additions and omissions

- `projects/DDETRS/` contains a DDETRS/DDETRSVLUni visual-grounding and language-guided detection tree.
- `setup.py:141-153` maps `detectron2.projects.ddetrs` into that directory.
- `detectron2/modeling/matcher.py:106-127` retains Detectron2 low-quality match propagation.
- `projects/DDETRS/ddetrs/models/deformable_detr/deformable_detr.py:261-262` adds an IoU branch controlled by `cfg.MODEL.USE_IOU_BRANCH`.
- The imported `projects/DDETRS/ddetrs/data/` directory is absent, although `ddetrs_vl_uni.py:32` imports `ObjDescription` and `train_net.py:43` imports `DetrDatasetMapper` from it. The training entry point is therefore incomplete as vendored.

## Build

```bash
cd detr2
python setup.py develop
```

Use the project environment documented in `docs/guidance/install.md`. Build artifacts under `build/` and `detectron2.egg-info/` are local outputs, not provenance evidence.

## Use boundary

The tree is retained for local build compatibility and code reference. Before external redistribution, identify the exact upstream revision and DDETRS source, restore the applicable license/NOTICE files, and resolve the missing `data/` package. See `NOTICE.md` and `docs/lit/CODE_INDEX.md`.
