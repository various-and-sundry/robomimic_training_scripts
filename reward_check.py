import h5py



file = h5py.File("../datasets/can/paired/low_dim_v15.hdf5", "r")



good_trajectories = []

bad_trajectories = []



for key in sorted(file["data"].keys()):

    rewards = file[f"data/{key}/rewards"][:]

    total_reward = rewards.sum()

    if total_reward > 0:

        good_trajectories.append(key)

    else:

        bad_trajectories.append(key)



print(f"Good: {len(good_trajectories)}, Bad: {len(bad_trajectories)}")

print("\033[92mGood")

print(good_trajectories)

print("\033[91mBad")

print(bad_trajectories)



file.close()

