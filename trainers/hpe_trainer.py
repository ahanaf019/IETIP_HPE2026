"""
Md. Ahanaf Arif Khan
May, 2026

HPE_Trainer: Supervised Head Pose Estimation
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torch.amp import GradScaler
from torchmetrics.regression import MeanAbsoluteError
from torch_ema import ExponentialMovingAverage

from config import Config
from losses import GeodesicLossWithPenalty
from utils.training_utils import infinite_iterator, ExponentialDecayLR, get_optimizer
from utils.utils import save_state
from utils.dataset_utils import (
    compute_euler_angles_from_rotation_matrices,
    compute_rotation_matrix_from_ortho6d,
)
from utils.experiment_tracker import ExperimentTracker
from utils.metric import NamedMetric



# Helpers
def ortho6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """(B, 6) ortho6d → (B, 3, 3) rotation matrix."""
    orig_shape = x.shape[:-1]
    return compute_rotation_matrix_from_ortho6d(x.reshape(-1, 6)).reshape(
        *orig_shape, 3, 3
    )


def device_type_str(device) -> str:
    """Return 'cuda' or 'cpu' string for torch.autocast."""
    return device if isinstance(device, str) else device.type


# Trainer
class HPE_Trainer:
    """Supervised Head Pose Estimation trainer."""

    def __init__(
        self,
        model  : nn.Module,
        config : Config,
        metrics= None,
        tracker: ExperimentTracker = None,
    ):
        self.config = config
        self.device = config.device
        self.model  = model.to(self.device)
        
        self.total_iters : int = config.total_iters
        self.val_freq : int = config.val_freq

        self.ema = ExponentialMovingAverage(self.model.parameters(), decay=config.ema_decay)
        
        self.optim = get_optimizer(self.model.parameters(), config=self.config)
        self.scaler = GradScaler(device=self.device)
        # Loss functions
        self.geo_loss = GeodesicLossWithPenalty(
            rotation_limit_degrees=config.rotation_limit, alpha=config.alpha, reduction="mean"
        )

        # scheduler
        self.scheduler = ExponentialDecayLR(
            self.optim, T_max=self.total_iters, eta_min=1e-5
        )

        print(f'Training steps        : {self.total_iters}')

        # Logging 
        self.tracker = tracker or ExperimentTracker(config.save_path)
        self.tracker.write_message("Trainer: HPE_Trainer")
        self.tracker.write_message(
            f"total_iters={self.total_iters}  ema_decay={config.ema_decay}  lr={config.lr}"
        )

        # Metrics
        self.metrics = metrics or [
            NamedMetric(MeanAbsoluteError(num_outputs=1), "mae"),
            NamedMetric(MeanAbsoluteError(num_outputs=1), "pitch"),
            NamedMetric(MeanAbsoluteError(num_outputs=1), "yaw"),
            NamedMetric(MeanAbsoluteError(num_outputs=1), "roll"),
        ]
        for m in self.metrics:
            m.to(self.device)

        # State
        self._global_iter       : int   = 0
        self._best_pose_val_mae : float = np.inf



    def fit( self, train_loader: DataLoader, val_loader: DataLoader):
        self.tracker.write_message(f"Train START:: {self.total_iters} iters, global_iter={self._global_iter}")

        es_counter = 0
        train_iter = infinite_iterator(train_loader)
        dt = device_type_str(self.device)
        val_loss, metrics_dict = 0.0, {}
        pbar = tqdm(range(self.total_iters), desc="[Sup]", unit="it", ncols=110, colour="green")
        
        
        for step in pbar:
            self._global_iter += 1

            self.model.train()
            images, targets, _ = next(train_iter)
            images  = images.to(self.device)
            targets = targets.float().to(self.device)

            self.optim.zero_grad()
            with torch.autocast(device_type=dt, dtype=torch.bfloat16):
                pred_6d, _ = self.model(images)
            with torch.autocast(device_type=dt, enabled=False):
                pred_R = ortho6d_to_rotmat(pred_6d.float())
                loss   = self.geo_loss(pred_R, targets)

            self.scaler.scale(loss).backward()

            clip = self.config.grad_clip_norm
            if clip != -1:
                self.scaler.unscale_(self.optim)
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
    
            self.scaler.step(self.optim)
            self.scaler.update()
            
            self.ema.update()
            self.scheduler.step()


            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{self.scheduler.get_last_lr()[-1]:.2e}",
                best_mae=f"{self._best_pose_val_mae:.4f}",
            )

            if self._global_iter % self.val_freq == 0:
                val_loss, metrics_dict = self.evaluate(val_loader, _type="val")
                self._log(
                    stage="sup",
                    train_loss=loss.item(),
                    val_loss=val_loss,
                    extra={**metrics_dict, "lr": self.scheduler.get_last_lr()[-1]},
                )
                val_mae = metrics_dict.get("val_mae", np.inf)
                es_counter += 1
                if val_mae < self._best_pose_val_mae:
                    self._best_pose_val_mae = val_mae
                    es_counter = 0
                    self._save_pose_checkpoint("best_pose", val_loss, metrics_dict)
                if es_counter >= self.config.early_stopping_patience:
                    pbar.write("  Early stopping.")
                    break

        self.tracker.write_message(
            f"Train END:: best_pose_val_mae={self._best_pose_val_mae:.5f}  "
            f"global_iter={self._global_iter}"
        )
        print("\nTraining complete.")


    # Evaluation
    def evaluate(
        self,
        loader          : DataLoader,
        use_progress_bar: bool = False,
        _type           : str  = "val",
        generate_err_df : bool = False,
        save_csv        : bool = False,
    ):
        self.model.eval()
        for m in self.metrics:
            m.reset()

        self.ema.store()
        self.ema.copy_to()

        dt = device_type_str(self.device)
        losses, rows = [], []
        data_iter = tqdm(loader, desc="  val", leave=False,
                         ncols=100, unit="batch") if use_progress_bar else loader

        with torch.inference_mode():
            for images, labels, (target_euler, _, _, _, paths) in data_iter:
                images = images.to(self.device)
                labels = labels.float().to(self.device)

                with torch.autocast(device_type=dt, dtype=torch.bfloat16):
                    outputs, _ = self.model(images)
                pred_R = ortho6d_to_rotmat(outputs.float())
                loss   = self.geo_loss(pred_R, labels)
                losses.append(loss.item())

                out_euler = compute_euler_angles_from_rotation_matrices(
                    pred_R, use_gpu=True, gpu_id=0, return_in_degrees=True
                )
                target_euler_t = (
                    torch.stack([target_euler[1], target_euler[0], target_euler[2]])
                    .transpose(0, 1).contiguous().to(self.device)
                )

                self.metrics[0].update(out_euler,       target_euler_t)
                self.metrics[1].update(out_euler[:, 0], target_euler_t[:, 0])
                self.metrics[2].update(out_euler[:, 1], target_euler_t[:, 1])
                self.metrics[3].update(out_euler[:, 2], target_euler_t[:, 2])

                if generate_err_df:
                    pred_np = out_euler.cpu().numpy()
                    gt_np   = target_euler_t.cpu().numpy()
                    for i in range(len(paths)):
                        pitch, yaw, roll = gt_np[i]
                        pp, py, pr       = pred_np[i]
                        mae = (abs(pitch - pp) + abs(yaw - py) + abs(roll - pr)) / 3.0
                        rows.append([paths[i], yaw, pitch, roll, py, pp, pr, mae])

        self.ema.restore()

        print(f"  Eval [{_type}] iter={self._global_iter}  loss={np.mean(losses):.4f}", end="  ")
        metrics_dict = {f"{_type}_{m.name}": m.compute().item() for m in self.metrics}
        print("  ".join(f"{k}={v:.4f}" for k, v in metrics_dict.items()))

        if generate_err_df:
            df = pd.DataFrame(
                rows,
                columns=["image_path", "yaw", "pitch", "roll",
                         "pred_yaw", "pred_pitch", "pred_roll", "mae"],
            )
            if save_csv:
                os.makedirs(f"{self.config.save_path}/eval_csv", exist_ok=True)
                csv_path = (
                    f"{self.config.save_path}/eval_csv/"
                    f"{_type}_iter_{self._global_iter}.csv"
                )
                df.to_csv(csv_path, index=False)
            return float(np.mean(losses)), metrics_dict, df

        return float(np.mean(losses)), metrics_dict


    # Checkpoint helpers
    def _save_pose_checkpoint(self, tag: str, val_loss: float, metrics_dict: dict):
        self.ema.store()
        self.ema.copy_to()
        path = os.path.join(self.config.save_path, f"pose_{tag}.pt")
        info = {
            "val_loss": val_loss, "global_iter": self._global_iter,
            **metrics_dict,
        }
        save_state(
            save_path=path, model=self.model, optim=self.optim,
            scheduler=self.scheduler, ema_model=self.ema, info=info,
        )
        self.ema.restore()
        self.tracker.write_message(
            f"Saved pose checkpoint:: {path}  "
            f"(val_loss={val_loss:.5f}  val_mae={metrics_dict.get('val_mae', float('nan')):.5f}  "
            f"iter={self._global_iter})"
        )

    # Logger helper
    def _log(self, stage: str, train_loss: float, val_loss: float, extra: dict = None):
        self.tracker.track("global_iter", self._global_iter)
        self.tracker.track("stage",       stage)
        self.tracker.track("train_loss",  train_loss)
        self.tracker.track("val_loss",    val_loss)
        for k, v in (extra or {}).items():
            self.tracker.track(k, v)
        self.tracker.log()
        self.tracker.save_to_json()