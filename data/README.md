# PAMAP2 data

Download PAMAP2 from the official UCI Machine Learning Repository. Do not
commit the raw data to this repository.

Expected layout:

```text
data/PAMAP2/PAMAP2_Dataset/Protocol/subject101.dat
data/PAMAP2/PAMAP2_Dataset/Protocol/subject102.dat
...
```

Generate the released 39-channel IMU-only archive:

```bash
python scripts/prepare_data.py --config configs/main_experiment.yaml
```

The released preprocessing order is:

1. fit mean and standard deviation on training subjects only;
2. standardise train, validation, and test;
3. create 512-step windows with stride 128;
4. sample full/hand/chest/ankle conditions with probabilities
   0.4/0.2/0.2/0.2;
5. add Gaussian noise with standard deviation 0.03;
6. zero the selected IMU block.

The default output has 39 channels. The legacy 40-channel archive can be
generated explicitly with `--keep-heart-rate`, but it is not the paper setting.
