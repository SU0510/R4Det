"""Build tiny train/val info pickles (first N frames, contiguous idx => real history)."""
import pickle, sys
src_dir, out_dir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
for split in ('train', 'val'):
    infos = pickle.load(open(f'{src_dir}/TJ4D_infos_{split}.pkl', 'rb'))
    sub = infos[:n]
    idx = [int(i['image']['image_idx']) for i in sub]
    assert all(b - a == 1 for a, b in zip(idx, idx[1:])), 'smoke subset must be contiguous'
    pickle.dump(sub, open(f'{out_dir}/smoke_infos_{split}.pkl', 'wb'))
    print(split, 'frames', len(sub), 'idx', idx[0], '..', idx[-1], 'GT boxes', sum(len(i['annos']['name']) for i in sub))
