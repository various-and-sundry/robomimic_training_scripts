# Pull down dataset.
```
python robomimic/scripts/download_datasets.py --tasks can --dataset_types paired --hdf5_types low_dim
```

# Use zero percent bad trajectory.
```
python Mask.py 0 ../datasets/can/paired/low_dim_v15.hdf5
```

# If you feel like it, make sure that the mask is set correctly
```
python mask_check.py ../datasets/can/paired/low_dim_v15.hdf5
```

# Train a single model to make sure that train.py is fixed now.
```
python train.py 1 really_good_model_name ../datasets/can/paired/low_dim_v15.hdf5 output/
```

# If that model has a close to 100 success rate, then we can train all the models.
```
bash run_experiments.sh
```
