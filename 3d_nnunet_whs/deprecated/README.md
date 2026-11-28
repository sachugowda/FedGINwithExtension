# Deprecated

`20_evaluate_fl_model.py` is a custom inference path for federated checkpoints. Its numbers were found to
disagree with the standard nnU-Net prediction route and **are not used in the paper**.
All federated 3D results are scored with `../scoring/rescore.py`, which writes the global weights into a
standard nnU-Net model folder and runs `nnUNetv2_predict`, like the centralized and local models
(`../code/15_evaluate_combined_model.py`, `../code/21_evaluate_local_baseline.py`).
