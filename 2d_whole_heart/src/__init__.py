"""
CARE2025_WHS_2D src package.

Contains 2D Whole Heart Segmentation pipeline:
- config.py:      configuration for 2D experiments
- dataset.py:     2D slice dataset + loaders
- model.py:       2D U-Net
- losses.py:      Dice + CrossEntropy losses
- metrics.py:     2D and 3D Dice evaluation
- trainer.py:     2D trainer with GIN / ProgRand options
- gin.py:         2D GIN augmentations
- prog_rand.py:   2D Progressive Random Convolutions
- semantic_prog_rand.py / src_gin.py / fl_utils.py: optional helpers

Binary experiments build on top of this core (see config_binary_lv.py, dataset_binary_lv.py).
"""

