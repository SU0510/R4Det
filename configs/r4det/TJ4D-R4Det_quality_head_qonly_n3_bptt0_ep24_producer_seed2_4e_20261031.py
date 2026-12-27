_base_ = './TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_4e_20261024.py'

# Three-producer frozen-readout replication. Only the producer checkpoint
# differs across the three configs; quality training seed, recipe and budget
# are identical.
load_from = (
    '/data/lurui/work_dirs/'
    'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028/'
    'epoch_24.pth')
