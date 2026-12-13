import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from datasets import *
from config import Config
from models import get_model
from trainers.hpe_trainer import HPE_Trainer
from utils.arg_parser import parse_testing_arguments
from utils.experiment_tracker import ExperimentTracker
from utils.utils import load_state, plot_from_db, set_reproducable


if __name__ == '__main__':
    args = parse_testing_arguments()
    config = Config.load_from_json(args.snapshot)
    config.train_db = 'None'
    config.db_dir = args.db_dir
    if config.seed != 0:
        set_reproducable(config.seed)

    tracker = ExperimentTracker(config.save_path, filename='test_results.txt')
    tracker.write_message(f'Testing snapshot from: {args.snapshot}')
    tracker.write_message(f'Test dataset: {args.test_db}')

    # Test data
    plot_count = 16

    if args.test_db == 'aflw2000':
        test_loader = create_AFLW2000_dataset(config)
    elif args.test_db in ('aflw2000_big_box', 'aflw2000_small_box'):
        test_loader = create_AFLW2000_dataset(config, dataset_subdir=f'AFLW2000_Mask/{args.test_db}')
    elif args.test_db in ('biwi30_test', 'biwi_test'):
        test_loader = create_BIWI_dataset(config, db_type=args.test_db)
    else:
        raise ValueError(f"Unsupported test_db: {args.test_db}")

    plot_from_db(test_loader, f'Validation Samples-{args.test_db}', save_path=config.save_path, count=plot_count)

    # Model 
    model = get_model(config).to(config.device)

    ckpt_path = f'{config.save_path}/pose_best_pose.pt'
    load_state(path=ckpt_path, model=model, optim=None, ema_model=None)
    tracker.write_message(f'Loaded weights: {ckpt_path}')

    # Create the trainer AFTER loading weights
    trainer = HPE_Trainer(model=model, config=config, tracker=tracker)

    # ── Testing ──────────────────────────────────────────────────────────────
    tracker.write_message('Testing...')
    test_loss, metrics_dict, _ = trainer.evaluate(
        test_loader,
        use_progress_bar=True,
        _type='test',
        generate_err_df=True,
        save_csv=True,
    )

    tracker.write_message(f'test_loss :\t{test_loss}')
    for key, value in metrics_dict.items():
        tracker.write_message(f'{key} :\t{value}')