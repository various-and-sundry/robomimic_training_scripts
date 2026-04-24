# Train a BC model on the dataset using whatever mask is currently set
#
# Claude help out with this, basically copying over the settings from
# the example. If the settings are lousy, I blame Claude.
#
# python train.py seed model_name path/to/dataset path/to/output/directory

import os 
import sys

import robomimic.utils.torch_utils as TorchUtils
from robomimic.config import config_factory
from robomimic.scripts.train import train

seed = int(sys.argv[1])
model_name = sys.argv[2]
dataset_path = sys.argv[3]
output_directory = sys.argv[4]

# Make a config
config = config_factory(algo_name="bc")

config.experiment.name = model_name
config.experiment.validate = False

config.experiment.save.enabled = True                      # turn on model saving
config.experiment.save.every_n_epochs = 50                 # save a checkpoint every 50 epochs
config.experiment.save.on_best_rollout_success_rate = True # save the best model by success rate
config.experiment.save.on_best_validation = False          # not using validation
config.experiment.save.on_best_rollout_return = False      # don't save based on rollout return

config.experiment.epoch_every_n_steps = 100                # each epoch is 100 gradient steps

config.experiment.rollout.enabled = True                   # enable rollout evaluation
config.experiment.rollout.n = 50                           # run 50 rollouts per evaluation
config.experiment.rollout.horizon = 400                    # max 400 steps per rollout (suitable for can task)
config.experiment.rollout.rate = 50                        # evaluate every 50 epochs
config.experiment.rollout.warmstart = 0                    # start rollouts from epoch 0
config.experiment.rollout.terminate_on_success = True      # stop rollout early if task succeeds

config.experiment.render = False                           # no on-screen rendering
config.experiment.render_video = True                      # save rollout videos
config.experiment.keep_all_videos = False                  # only keep videos for saved checkpoints
config.experiment.video_skip = 5                           # record every 5th frame in videos

config.train.data = os.path.abspath(dataset_path)          # absolute path to the HDF5 file
config.train.output_dir = output_directory                 # where to write results
config.train.hdf5_filter_key = "train"                     # use the "train" mask from set_mask.py
config.train.hdf5_cache_mode = "all"                       # cache entire dataset in memory (fast for low-dim)
config.train.hdf5_use_swmr = True                          # enable parallel-safe reading
config.train.hdf5_normalize_obs = False                    # don't normalize observations
config.train.num_data_workers = 0                          # no parallel data loading (fine for low-dim)
config.train.seq_length = 10                               # fetch sequences of length 10
config.train.batch_size = 100                              # batch size
config.train.num_epochs = 3000                             # train for 2000 epochs
config.train.seed = seed                              # set the random seed (varies per run)
config.train.cuda = True                                   # use GPU if available
config.train.goal_mode = None                              # no goal conditioning
config.train.dataset_keys = ("actions", "rewards", "dones")  # keys to load from HDF5

# use the low-dim observation keys for the can task
config.observation.modalities.obs.low_dim = [
    "robot0_eef_pos",          # end effector position
    "robot0_eef_quat",         # end effector orientation
    "robot0_gripper_qpos",     # gripper joint positions
    "object",                  # object state
]
config.observation.modalities.obs.rgb = []       # no image observations
config.observation.modalities.goal.low_dim = []  # no goal observations
config.observation.modalities.goal.rgb = []      # no goal images

# ---- algorithm config (BC with GMM policy) ----
config.algo.optim_params.policy.learning_rate.initial = 1e-4    # learning rate
config.algo.optim_params.policy.regularization.L2 = 0.00       # no L2 regularization
config.algo.gmm.enabled = True                   # use Gaussian Mixture Model policy
config.algo.gmm.num_modes = 5                    # 5 GMM modes
config.algo.gmm.min_std = 0.0001                 # minimum std from network
config.algo.gmm.std_activation = "softplus"      # activation for std output
config.algo.gmm.low_noise_eval = True            # use low noise at test time

# ---- RNN config ----
config.algo.rnn.enabled = True                   # enable RNN (makes this BC-RNN)
config.algo.rnn.horizon = 10                     # RNN unroll length (matches seq_length)
config.algo.rnn.hidden_dim = 1200                # RNN hidden dimension
config.algo.rnn.rnn_type = "LSTM"                # use LSTM
config.algo.rnn.num_layers = 2                   # 2 LSTM layers
config.algo.rnn.open_loop = False                # use full observation sequences
config.algo.rnn.kwargs.bidirectional = False      # unidirectional RNN

''' Uncomment for debugging
config.experiment.epoch_every_n_steps = 3      # only 3 gradient steps per epoch
config.train.num_epochs = 2                    # only 2 epochs total
config.experiment.save.every_n_epochs = 1      # save every epoch
config.experiment.rollout.rate = 1             # rollout every epoch
config.experiment.rollout.n = 2                # only 2 rollouts
config.experiment.rollout.horizon = 10         # very short rollouts
'''

# pick GPU if available, otherwise CPU
device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)

print(f"Starting training: {model_name} (seed={seed})")
print(f"Dataset: {dataset_path}")
print(f"Judging success by: rollout success rate (no validation)")

# call robomimic's train function directly
train(config, device=device)
