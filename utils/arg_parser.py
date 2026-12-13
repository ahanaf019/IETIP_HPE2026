import argparse

def parse_arguments():
    parser = argparse.ArgumentParser(description="Head Pose Estimation by ahanaf019")

    # Add arguments
    parser.add_argument('--working_dir', type=str, required=False, help='The directory to save weights, results, figures, configs etc')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam', help='Optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--model', type=str, required=False, help='Model name')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--early_stopping_patience', type=int, default=30, help='Patience for Early Stopping')
    parser.add_argument('--image_size', type=none_or_int, default=224, help='Image size')
    parser.add_argument('--db_dir', type=str, required=False, help='Dataset directory')
    parser.add_argument('--train_db', type=str, required=False, help='Dataset to train the model. use \"None when not training\"')
    parser.add_argument('--test_db', type=str, required=False, help='Dataset for evaluation. use \"None when not testing\"')
    parser.add_argument('--train_size', type=float, default=1.0, help='Percent of training data to use for for training')
    parser.add_argument('--rotation_limit', type=float, default=89.99, help='The rotation limit to take')
    parser.add_argument('--seed', type=int, default=0, help='Set random seed (0=random, others=set seed)')
    parser.add_argument('--db_worker_count', type=int, default=1, help='Number of worker processes for loading the datasets')
    parser.add_argument('--grad_clip_norm', type=float, default=-1, help='Gradient Clipping: -1: no clipping, others: clip grad')
    parser.add_argument('--train_progress_bar', type=str2bool, default=True, help='Show progress bar during training')
    parser.add_argument('--num_warmup_epochs', type=int, default=5, help='Number of warmup epochs')
    parser.add_argument('--alpha', type=float, default=0.1, help='Weight of the rotation range penalty') # Add for Alpha parsing

    parser.add_argument('--use_ema', type=str2bool, default=False, help='Use Exponential Moving Average')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='Decay value of EMA')

    parser.add_argument('--use_label_noise', type=str2bool, default=False, help='Whether to add label noise')
    parser.add_argument('--crop_face', type=str2bool, default=False, help='Whether to crop faces from images using landmarks')
    parser.add_argument('--db_mode', type=str, default='default', help='Whether to use the entire dataset or do balanced sampling. Options: default, balanced_sample')
    parser.add_argument('--comment', type=str, default='experiment', help='Write a comment about the experiment')
    parser.add_argument('--resume', type=str2bool, default=False, help='Resume from snapshot')
    parser.add_argument('--snapshot', type=str, required=False, help='Snapshot directory to resume from')

    # Training Args
    parser.add_argument('--total_iters', type=int, required=False, default=20000, help='Number of training iterations')
    parser.add_argument('--val_freq', type=int, required=False, default=500, help='Validate every N iterations')

    # Parse them
    args = parser.parse_args()
    return args

def parse_testing_arguments():
    parser = argparse.ArgumentParser(description="Head Pose Estimation by ahanaf019")

    # Add arguments
    parser.add_argument('--snapshot', type=str, required=True, help='The directory where weights, results, configs etc are saved.')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--db_dir', type=str, required=True, help='Dataset directory')
    parser.add_argument('--test_db', type=str, required=True, help='Dataset for evaluation')
    parser.add_argument('--seed', type=int, default=0, help='Set random seed (0=random, others=set seed)')
    parser.add_argument('--db_worker_count', type=int, default=1, help='Number of worker processes for loading the datasets')

    # Parse them
    args = parser.parse_args()
    return args


def none_or_int(value):
    if value == 'None':
        return None
    return int(value)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', '1', 'yes', 'y'):
        return True
    elif v.lower() in ('false', '0', 'no', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')