# Train a model on a dataset using some percentage of 
# good vs bad trajectories
#
# python mask.py bad_percentage path/to/dataset

import h5py      
import sys

# Pair up the good and bad trajectories in a nice data structure
demo_pairs = []
for i in range(0, 200, 2):
    good_demo = f"demo_{i+1}"   # odd = good
    bad_demo = f"demo_{i}"      # even = bad
    demo_pairs.append((good_demo, bad_demo))

# Figure out the number of good vs bad trajectories needed
bad_precentage = int(sys.argv[1])
good_precentage = 100 - int(sys.argv[1])

selected_demos = []

# For the first good_precentage pairs, take the good trajectory
for i in range(good_precentage):
    selected_demos.append(demo_pairs[i][0])

# For rest, take the bad trajectory
for i in range(good_precentage, 100):
    selected_demos.append(demo_pairs[i][1])

# Modify our dataset file
dataset_file = h5py.File(sys.argv[2], "a")

# Create a mask group 
if "mask" not in dataset_file:
    dataset_file.create_group("mask")

# Delete old mask
if "mask/train" in dataset_file:
    del dataset_file["mask/train"]

# Take the trajectories we selected and shove them in
dataset_file["mask/train"] = [s.encode("utf-8") for s in selected_demos]

# Close the file
dataset_file.close()
