"""Index filtering WITHOUT reconstructing the parent's temporal history."""
import hashlib
import json
import numpy as np
from torch.utils.data import Dataset
from mmdet.datasets import DATASETS
from mmdet3d.datasets import build_dataset


@DATASETS.register_module()
class BoxQuerySequenceSubset(Dataset):
    def __init__(self, dataset, split_file, role='fit'):
        if role not in ('fit', 'calibration'):
            raise ValueError('reader fitting/calibration must use training data only')
        self.dataset = build_dataset(dataset)
        with open(split_file) as f:
            split = json.load(f)
        with open(dataset['ann_file'], 'rb') as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != split['train_ann_sha256']:
            raise ValueError('training annotation hash changed')
        self.indices = split[role]
        ids = [int(x['image']['image_idx']) for x in self.dataset.data_infos]
        if ids != split['frame_ids']:
            raise ValueError('temporal source ordering changed')
        self.CLASSES = self.dataset.CLASSES
        self.flag = np.zeros(len(self.indices), dtype=np.uint8)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        # The full parent's __getitem__ still sees its original N4 neighbours.
        return self.dataset[self.indices[index]]

    def get_cat_ids(self, index):
        return self.dataset.get_cat_ids(self.indices[index])
