import os
from config.config_loader import Config
from training.trainer import Trainer


def main():

    # FIX PATH
    cfg_path = os.path.join("config", "train.yaml")

    cfg = Config(cfg_path).cfg

    trainer = Trainer(cfg)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n🛑 Training stopped safely")
        trainer.save_checkpoint("interrupt.ckpt")


if __name__ == "__main__":
    main()