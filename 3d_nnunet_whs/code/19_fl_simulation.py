"""
19_fl_simulation.py — Single-process Federated Learning simulation.
K=3 clients: CT-A (Dataset005), CT-B (Dataset006), MRI-CD (Dataset002).
FedAvg aggregation, weighted by each client's dataset size.
"""
import os
import sys
import argparse
import copy
import json
import torch
import numpy as np

_candidates = [
    "/mnt/scratch1/sachindu/CARE-WHS-2026",
    "/mnt/scratch1/sachindu/FL-ALLDATA/CARE-WHS-2026",
]
PROJECT_ROOT = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])

os.environ["nnUNet_raw"] = os.path.join(PROJECT_ROOT, "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = os.path.join(PROJECT_ROOT, "nnUNet_preprocessed")
os.environ["nnUNet_results"] = os.path.join(PROJECT_ROOT, "nnUNet_results")
os.environ["nnUNet_compile"] = "false"

from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from batchgenerators.utilities.file_and_folder_operations import load_json, join


CLIENTS = {
    "CT_A": {"dataset_id": 5, "n_cases": 20},
    "CT_B": {"dataset_id": 6, "n_cases": 20},
    "MRI_CD": {"dataset_id": 2, "n_cases": 20},
}


def get_trainer_class(trainer_name):
    import nnunetv2
    nnunetv2_path = os.path.dirname(nnunetv2.__file__)
    trainer_class = recursive_find_python_class(
        join(nnunetv2_path, "training", "nnUNetTrainer"),
        trainer_name,
        "nnunetv2.training.nnUNetTrainer"
    )
    if trainer_class is None:
        raise RuntimeError(f"Could not find trainer class {trainer_name}")
    return trainer_class


def build_client_trainer(trainer_class, dataset_id, fold=0, device=torch.device("cuda")):
    dataset_name = None
    for name in os.listdir(os.environ["nnUNet_preprocessed"]):
        if name.startswith(f"Dataset{dataset_id:03d}"):
            dataset_name = name
            break
    if dataset_name is None:
        raise RuntimeError(f"Could not find preprocessed dataset for ID {dataset_id}")

    preprocessed_folder = join(os.environ["nnUNet_preprocessed"], dataset_name)
    plans = load_json(join(preprocessed_folder, "nnUNetPlans.json"))
    dataset_json = load_json(join(preprocessed_folder, "dataset.json"))

    if "continue_training" not in plans:
        plans["continue_training"] = False

    trainer = trainer_class(
        plans=plans, configuration="3d_fullres", fold=fold,
        dataset_json=dataset_json, device=device,
    )
    trainer.initialize()

    trainer.dataloader_train, trainer.dataloader_val = trainer.get_dataloaders()

    return trainer, dataset_name


def get_model_state(trainer):
    return copy.deepcopy(trainer.network.state_dict())


def set_model_state(trainer, state_dict):
    trainer.network.load_state_dict(state_dict)


def fedavg_aggregate(client_states, client_weights):
    total_weight = sum(client_weights)
    normalized_weights = [w / total_weight for w in client_weights]

    avg_state = copy.deepcopy(client_states[0])
    for key in avg_state.keys():
        if avg_state[key].dtype in (torch.float32, torch.float64, torch.float16):
            avg_state[key] = sum(
                client_states[i][key].float() * normalized_weights[i]
                for i in range(len(client_states))
            ).to(avg_state[key].dtype)
    return avg_state


def train_one_local_epoch(trainer):
    trainer.network.train()
    trainer.on_epoch_start()
    trainer.on_train_epoch_start()

    train_outputs = []
    for _ in range(trainer.num_iterations_per_epoch):
        batch = next(trainer.dataloader_train)
        loss_dict = trainer.train_step(batch)
        train_outputs.append(loss_dict)

    trainer.on_train_epoch_end(train_outputs)

    avg_loss = float(np.mean([o['loss'] for o in train_outputs]))
    return avg_loss


def validate_one_local_epoch(trainer):
    trainer.network.eval()
    trainer.on_validation_epoch_start()

    val_outputs = []
    for _ in range(trainer.num_val_iterations_per_epoch):
        val_outputs.append(trainer.validation_step(next(trainer.dataloader_val)))

    trainer.on_validation_epoch_end(val_outputs)
    trainer.on_epoch_end()

    mean_fg_dice = trainer.logger.get_value('mean_fg_dice', step=-1)
    return float(mean_fg_dice)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", default="nnUNetTrainer")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--checkpoint_every", type=int, default=50)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"[Seed] {args.seed}")

    run_name = args.run_name or f"FL_{args.trainer}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required.")

    trainer_class = get_trainer_class(args.trainer)

    print(f"{'='*70}")
    print(f"FL Simulation: {run_name}")
    print(f"Trainer: {args.trainer}  |  Rounds: {args.rounds}  |  Clients: {list(CLIENTS.keys())}")
    print(f"{'='*70}")

    client_trainers = {}
    for client_name, info in CLIENTS.items():
        print(f"\nInitializing client: {client_name} (Dataset{info['dataset_id']:03d})")
        trainer, dataset_name = build_client_trainer(
            trainer_class, info["dataset_id"], fold=args.fold, device=device
        )
        client_trainers[client_name] = trainer
        print(f"  -> {dataset_name}, {trainer.num_iterations_per_epoch} iterations/epoch")

    global_state = get_model_state(client_trainers["CT_A"])

    save_dir = os.path.join(os.environ["nnUNet_results"], "FL_experiments", run_name)
    os.makedirs(save_dir, exist_ok=True)

    start_round = 0
    round_log = []
    best_min_val_dice = -1.0
    best_round = -1

    existing_ckpts = [f for f in os.listdir(save_dir) if f.startswith("global_model_round") and f.endswith(".pth")]
    if existing_ckpts:
        latest = max(existing_ckpts, key=lambda f: int(f.replace("global_model_round", "").replace(".pth", "")))
        ckpt_path = os.path.join(save_dir, latest)
        print(f"\n[Resume] Found checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        global_state = ckpt["network_weights"]
        start_round = ckpt["round"]
        print(f"[Resume] Resuming from round {start_round}")

        log_path = os.path.join(save_dir, "round_log_partial.json")
        if os.path.exists(log_path):
            with open(log_path) as f:
                round_log = json.load(f)
            for entry in round_log:
                val_dices = [entry[f"{c}_val_dice"] for c in CLIENTS if f"{c}_val_dice" in entry]
                if val_dices:
                    min_val = min(val_dices)
                    if min_val > best_min_val_dice:
                        best_min_val_dice = min_val
                        best_round = entry["round"]
            print(f"[Resume] Best so far: round {best_round}, min_val_dice={best_min_val_dice:.4f}")

    for round_idx in range(start_round, args.rounds):
        client_states = []
        client_weights = []
        round_losses = {}
        round_val_dices = {}

        for client_name, trainer in client_trainers.items():
            set_model_state(trainer, global_state)

            trainer.current_epoch = round_idx
            avg_loss = train_one_local_epoch(trainer)
            val_dice = validate_one_local_epoch(trainer)

            round_losses[client_name] = avg_loss
            round_val_dices[client_name] = val_dice

            client_states.append(get_model_state(trainer))
            client_weights.append(CLIENTS[client_name]["n_cases"])

        global_state = fedavg_aggregate(client_states, client_weights)

        min_val_dice_this_round = min(round_val_dices.values())
        is_new_best = min_val_dice_this_round > best_min_val_dice

        loss_str = "  ".join(f"{k}={v:.4f}" for k, v in round_losses.items())
        val_str = "  ".join(f"{k}_val={v:.4f}" for k, v in round_val_dices.items())
        best_marker = "  <-- NEW BEST" if is_new_best else ""
        print(f"Round {round_idx+1}/{args.rounds}  {loss_str}  |  {val_str}{best_marker}")

        log_entry = {"round": round_idx + 1}
        log_entry.update({k: v for k, v in round_losses.items()})
        log_entry.update({f"{k}_val_dice": v for k, v in round_val_dices.items()})
        round_log.append(log_entry)

        if is_new_best:
            best_min_val_dice = min_val_dice_this_round
            best_round = round_idx + 1
            best_ckpt_path = os.path.join(save_dir, "global_model_BEST.pth")
            torch.save({"round": best_round, "network_weights": global_state,
                        "min_val_dice": best_min_val_dice}, best_ckpt_path)

        if (round_idx + 1) % args.checkpoint_every == 0 or (round_idx + 1) == args.rounds:
            ckpt_path = os.path.join(save_dir, f"global_model_round{round_idx+1}.pth")
            torch.save({"round": round_idx + 1, "network_weights": global_state}, ckpt_path)
            print(f"  [Checkpoint] Saved -> {ckpt_path}")

            with open(os.path.join(save_dir, "round_log_partial.json"), "w") as f:
                json.dump(round_log, f, indent=2)

    with open(os.path.join(save_dir, "round_log.json"), "w") as f:
        json.dump(round_log, f, indent=2)

    print(f"\n{'='*70}")
    print(f"FL Simulation complete. Final model saved in {save_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()