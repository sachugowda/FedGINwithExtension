# Federated Learning Project

This project implements a federated learning system for medical image segmentation using PyTorch and Flower (flwr).

## Setup Instructions

1. Create a new UV environment:
```bash
uv venv
```

2. Activate the UV environment:
```bash
source .venv/bin/activate
```

3. Install dependencies using UV:
```bash
uv pip install -r requirements.txt
```

## Project Structure
- `clients/`: Contains client implementation files
  - `ct_client.py`: CT modality client implementation
- `dataset.py`: Dataset handling
- `model.py`: UNet model implementation
- `utiles.py`: Utility functions
- `fl_experiment_config.py`: Configuration settings

## Running the Project

1. Start the server (if you're running the server):
```bash
python server.py
```

2. Start the CT client:
```bash
python clients/ct_client.py
```

## Requirements
- CUDA-capable GPU (recommended)
- Python 3.8+
- PyTorch 2.0+
- Flower (flwr) 1.5+
- Other dependencies as listed in requirements.txt

## Data
Make sure to set up your data directories as specified in `fl_experiment_config.py`:
- Training data: Set in `TRAIN_FOLDER`
- Validation data: Set in `VAL_CT_FOLDER` 