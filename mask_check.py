# Print out what the current mask on the dataset looks like
# python mask_check.py path/to/dataset

import h5py
import sys

dataset_file = h5py.File(sys.argv[1], "r")

# Loop over any masks
for key_name in sorted(dataset_file["mask"].keys()):

    # read the demo names from current mask
    demos = [d.decode("utf-8") for d in dataset_file[f"mask/{key_name}"][:]]

    # count good vs bad
    good = [d for d in demos if int(d.split("_")[1]) % 2 == 1]
    bad = [d for d in demos if int(d.split("_")[1]) % 2 == 0]

    print(f"=== mask/{key_name} ===")
    print(f"  Total demos: {len(demos)}")
    print(f"  Good (odd):  {len(good)}")
    print(f"  Bad (even):  {len(bad)}")
    print(f"  Demos: {sorted(demos, key=lambda x: int(x.split('_')[1]))}")
    print()

dataset_file.close()

