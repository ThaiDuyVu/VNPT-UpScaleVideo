import torch
from torch.utils.data import DataLoader

from datasets.video_dataset import VideoDataset
from models.full_model import VideoSRModel
from losses.total_loss import TotalLoss

from training.checkpoint import CheckpointManager
from training.engine_utils import clip_gradients

from utils.device import get_device


class Trainer:

    def __init__(self, cfg):

        self.cfg = cfg

        # ======================================================
        # DEVICE (AUTO: CUDA / MPS / CPU)
        # ======================================================
        self.device = get_device()

        # ======================================================
        # MODEL
        # ======================================================
        self.model = VideoSRModel().to(self.device)

        # ======================================================
        # LOSS
        # ======================================================
        self.criterion = TotalLoss(device=self.device)

        # ======================================================
        # DATASET
        # ======================================================
        self.dataset = VideoDataset(
            root_dir="data/extracted_frames",
            window_size=5,
            augment=True
        )

        # ======================================================
        # DATALOADER CONFIG (AUTO ENV)
        # ======================================================
        is_cuda = torch.cuda.is_available()

        self.dataloader_config = {
            "num_workers": 4 if is_cuda else 0,
            "pin_memory": True if is_cuda else False,
        }

        self.loader = DataLoader(
            self.dataset,
            batch_size=cfg.get("dataset", {}).get("dataloader", {}).get("train", {}).get("batch_size", 1),
            shuffle=True,
            num_workers=self.dataloader_config["num_workers"],
            pin_memory=self.dataloader_config["pin_memory"]
        )

        # ======================================================
        # OPTIMIZER
        # ======================================================
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg["optimizer"]["lr"],
            betas=tuple(cfg["optimizer"]["betas"])
        )

        # ======================================================
        # CHECKPOINT
        # ======================================================
        self.ckpt = CheckpointManager(cfg)

        # ======================================================
        # TRAIN CONFIG
        # ======================================================
        self.epochs = cfg["training"]["total_epochs"]

        self.grad_clip = cfg["training"]["grad_clip"]["enabled"]
        self.max_norm = cfg["training"]["grad_clip"]["max_norm"]

    # ======================================================
    # TRAIN LOOP
    # ======================================================
    def train(self):

        best_loss = float("inf")

        print(f"🚀 Training on device: {self.device}")

        for epoch in range(self.epochs):

            self.model.train()
            total_loss = 0

            for step, (lr_seq, hr) in enumerate(self.loader):

                lr_seq = lr_seq.to(self.device)
                hr = hr.to(self.device)

                # ---------------- FORWARD ----------------
                pred = self.model(lr_seq)

                loss, logs = self.criterion(pred, hr)

                # ---------------- BACKWARD ----------------
                self.optimizer.zero_grad()
                loss.backward()

                # ---------------- GRAD CLIP ----------------
                if self.grad_clip:
                    clip_gradients(self.model, self.max_norm)

                self.optimizer.step()

                total_loss += loss.item()

                # ---------------- LOGGING ----------------
                if step % 50 == 0:
                    print(f"[E{epoch} S{step}] loss={loss.item():.4f}")

            # ==================================================
            # EPOCH END
            # ==================================================
            avg_loss = total_loss / len(self.loader)

            is_best = avg_loss < best_loss
            if is_best:
                best_loss = avg_loss

            self.ckpt.save(
                self.model,
                self.optimizer,
                epoch,
                {"train_loss": avg_loss},
                is_best=is_best
            )

            print(f"📊 Epoch {epoch} done | avg_loss={avg_loss:.4f}")