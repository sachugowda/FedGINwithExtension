# FedGIN with extension

Code, configurations, split files and per-patient results for the journal extension of FedGIN:

> *Federated Learning for Cross-Modality Medical Image Segmentation via Augmentation-Driven Generalization*
> (BMC Medical Imaging, under revision; preprint: arXiv:2602.20773).
> The conference version (MICCAI 2025, arXiv:2508.05137) is at <https://github.com/sachugowda/FedGIN>.

**Scope.** Federation is *simulated* on one machine. No secure aggregation, differential privacy or
privacy-attack evaluation is implemented; the framework only avoids centralizing raw images.

## Layout

| Folder | Content |
|---|---|
| `3d_nnunet_whs/` | 3D whole-heart experiments with nnU-Net v2.8.1 (CT centers A, B; MRI centers C&D; held-out CT center G and MRI center E) |
| `3d_nnunet_whs/code/` | dataset conversion (`03`), combined dataset (`14`), local-baseline datasets (`18`), FL simulation (`19`), evaluation of centralized and local models (`04`, `12`, `15`, `21`) |
| `3d_nnunet_whs/gin/` | `gin_3d.py` and `nnUNetTrainerGIN.py` (copy both into `nnunetv2/training/nnUNetTrainer/variants/`) |
| `3d_nnunet_whs/plans/` | nnU-Net plans, fingerprints, dataset files and `splits_final.json` of the four datasets |
| `3d_nnunet_whs/scoring/rescore.py` | validated scoring of federated checkpoints through the standard `nnUNetv2_predict` route |
| `3d_nnunet_whs/deprecated/` | an earlier custom scorer that is **not** used for any reported number (see its README) |
| `3d_nnunet_whs/results/` | round logs, held-out results and per-patient tables of the FedGIN runs |
| `results/3d_rescored_per_patient/` | per-patient scores of all re-scored 3D runs (FedAvg, FedGIN, local-GIN) |
| `analysis/` | statistics: mean ± SD over runs, paired comparisons, per-structure tables |
| `2d_abdominal/` | 2D limited-data abdominal experiments (Flower federation, centralized and comparator scripts, test scripts) |
| `2d_whole_heart/` | 2D whole-heart experiments (centralized and federated, with GIN and comparator augmentations) |
| `manifests/` | split manifests |

## Data (not redistributed)

* CARE whole-heart segmentation data (CARE 2025 and CARE 2026 releases): obtain from the challenge organizers under their terms.
* AMOS (2022 release), TotalSegmentator CT v2.0.1 (doi:10.5281/zenodo.10047292) and TotalSegmentator MRI v1.0.0, 298 scans (doi:10.5281/zenodo.11367005).
* Abdominal tasks are separate binary tasks per organ. For each organ only the cases that carry that organ's label are used; left and right kidney are merged. All splits are by patient, before 2D slices are extracted.
  The 60 MRI test cases are all AMOS MRI cases with annotations for all five organs; 60 CT test cases were drawn at random (seed 123).

## 3D whole heart (nnU-Net)

Software: Python 3.10, PyTorch 2.5.1 (CUDA 12.1), nnU-Net 2.8.1 (unmodified apart from the two GIN files); NVIDIA A40.
`3d_nnunet_whs/requirements_3d.txt` lists the packages.

Set-up that was used
* Clients: CT-A (Dataset005), CT-B (Dataset006), MRI-CD (Dataset002), 20 volumes each; FedAvg weighted by number of volumes (equal weights).
* The three client plans are identical (3d_fullres, patch 96×160×160, batch size 2, target spacing 1.05×0.972×0.972 mm, nnU-Net z-score normalization).
* The centralized model (Dataset003) has its own, automatically generated plan: target spacing 1.0×0.972×0.972 mm; images are scaled by `14_build_combined_dataset.py` (CT: HU window to [0,1]; MRI: per-volume z-score, clip [-3,3], rescale to [0,1]) and the plan uses no normalization. The two pipelines are therefore not preprocessed identically.
* Federated training: 1000 rounds × 250 iterations per client; optimizer state kept per client; the global model is the round with the highest *minimum* validation Dice over clients. Centralized training: 1000 epochs × 250 iterations.
* GIN is applied to every training batch after the standard nnU-Net augmentation, never at validation or test.
* Defaults: Dice+CE loss, SGD (Nesterov, momentum 0.99), learning rate 0.01 with polynomial decay, weight decay 3e-5, foreground oversampling 33%.
* Federated seeds 1–3 (seed 1 was run without an explicit seed; seeds 2 and 3 were seeded). A 1000-round run took roughly 60–115 hours on one A40.
* The centralized and federated runs use the same pool of 60 cases, but their fold-0 splits differ (centralized: 48 train / 12 validation; each client: 16 / 4).

Order of the scripts (edit the project paths at the top of each script; they point to the original machine)
```bash
python 3d_nnunet_whs/code/03_convert_to_nnunet.py --mode holdout       # CT / MRI datasets, held-out centers G and E
python 3d_nnunet_whs/code/14_build_combined_dataset.py                  # Dataset003 (centralized)
python 3d_nnunet_whs/code/18_build_local_baseline_datasets.py           # local single-center datasets
# centralized / local models: standard nnU-Net training, fold 0 (trainer nnUNetTrainer or nnUNetTrainerGIN)
python 3d_nnunet_whs/code/19_fl_simulation.py --trainer nnUNetTrainerGIN --run_name FL_GIN_seed2 --seed 2
python 3d_nnunet_whs/code/15_evaluate_combined_model.py --trainer nnUNetTrainerGIN --checkpoint checkpoint_best.pth
python 3d_nnunet_whs/code/21_evaluate_local_baseline.py --dataset_id 5 --model_name CT_A_only
# federated checkpoints: see the header of 3d_nnunet_whs/scoring/rescore.py
python analysis/stats.py results/3d_rescored_per_patient
```
HD95 is the 95th percentile of the pooled bidirectional surface distances and is undefined (excluded and counted) when the prediction or the reference is empty.

## 2D abdominal (limited data)

`2d_abdominal/FL-smalldata/` is the Flower federation (PyTorch 2.6 to 2.7, Flower 1.18 to 1.20; the exact versions are recorded per run in the experiment logs). Settings are in `clients/fl_experiment_config.py`: MRI:CT data ratio (`1:1`, `1:2`, `1:5`, `ALL`), seed (42, 123, 215) and the augmentation switches.
All methods share the same training code: AdamW (learning rate 5e-4), batch size 16, 100 rounds with one local epoch; aggregation is Flower FedAvg weighted by the number of training slices.
Centralized and single-site scripts are in `Small_Data/` and `AllData-Central/`; the test scripts are in `Test/`.

## 2D whole heart

See `2d_whole_heart/README.md`. Centralized and MRI-only models were trained for 100 epochs with the best-validation checkpoint kept; the federated runs are single runs.

## Notes

* Paths inside the scripts are those of the original machine and must be edited.
* Model checkpoints and image data are not included.

## License

The code of this repository is released under the Apache License 2.0 (see `LICENSE`). Third-party components and datasets keep their own licences; see `NOTICE`.
