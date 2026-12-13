from utils.arg_parser import parse_arguments
from config import Config
from datasets import *
from utils.utils import plot_from_db, set_reproducable

from trainers.hpe_trainer import HPE_Trainer
from models import get_model



if __name__ == '__main__':
    args = parse_arguments()

    if args.resume:
        config = Config.load_from_json(args.snapshot)
        config.resume = True
        config.snapshot = args.snapshot
    else:
        config = Config(**vars(args))

    if config.seed != 0:
        set_reproducable(config.seed)

    # Training data
    if config.train_db == '300w-lp':
        train_loader = create_300WLP_dataset(config)
    elif config.train_db == 'biwi70_train':
        train_loader = create_BIWI_dataset(config, db_type='biwi70_train')
    else:
        raise ValueError(f"Unsupported train_db: {config.train_db}")

    plot_from_db(train_loader, f'Train Samples-{config.train_db}', save_path=config.save_path)

    # Validation data
    if config.test_db == 'aflw2000':
        val_loader = create_AFLW2000_dataset(config)
    elif config.test_db in ('biwi30_test', 'biwi_test'):
        val_loader = create_BIWI_dataset(config, db_type=config.test_db)
    else:
        raise ValueError(f"Unsupported test_db: {config.test_db}")
    
    plot_from_db(val_loader, f'Validation Samples-{config.test_db}', save_path=config.save_path, count=16)


    # Model and training
    model = get_model(config).to(config.device)

    trainer = HPE_Trainer(model=model, config=config)
    trainer.fit(train_loader, val_loader)