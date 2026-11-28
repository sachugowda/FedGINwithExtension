"""
nnUNetTrainerGIN.py — Custom nnU-Net trainer integrating 3D GIN augmentation.
"""
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.gin_3d import GIN3D


class nnUNetTrainerGIN(nnUNetTrainer):
    def initialize(self):
        super().initialize()
        self.gin = GIN3D(device=self.device)
        self.print_to_log_file(
            "nnUNetTrainerGIN initialized — GIN augmentation active."
        )

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        with torch.no_grad():
            data = self.gin(data)
        batch['data'] = data
        return super().train_step(batch)

