import torch
import os


class CheckpointManager:

    def __init__(self, cfg):

        self.dir = cfg["checkpoint"]["save_dir"]
        os.makedirs(self.dir, exist_ok=True)

    def save(self, model, optimizer, epoch, metrics, is_best=False):

        path = os.path.join(self.dir, f"epoch_{epoch}.pth")

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics
        }, path)

        if is_best:
            best_path = os.path.join(self.dir, "best.pth")
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "metrics": metrics
            }, best_path)