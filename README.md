# PKGraphGPS

PKGraphGPS is a dose-aware, multi-task graph neural network for predicting pharmacokinetic (PK) parameters from molecular structure and administered dose. It combines atom-level and functional-group-level GraphGPS representations with a learned dose encoding. Each GraphGPS stack integrates local message passing and global attention, with random-walk structural encodings.

The learning workflow uses physiologically based pharmacokinetic (PBPK) simulations for pretraining, followed by fine-tuning on experimental PK data. The model predicts 45 targets: nine PK endpoints across humans, mice, rats, monkeys, and dogs. The endpoints are intravenous and oral AUC, intravenous and oral half-life, oral Cmax and Tmax, clearance (CL), volume of distribution (Vd), and bioavailability (F).

To make PKGraphGPS convenient for researchers to use, we provide a **[PKGraphGPS Web server](https://y-w-z-pkgraphgps.hf.space/)**.

## Workflow

![PKGraphGPS workflow: PBPK input preparation, simulation, and model training](imgs/workflow.png)

## Model architecture

![PKGraphGPS model architecture](imgs/model%20architecture.png)

## Repository contents

| Path | Description |
| --- | --- |
| `models/` | PKGraphGPS architecture and model initialization |
| `scripts/` | Molecular graph construction, functional-group partitioning, and training/evaluation utilities |
| `config.py` | Configuration defaults |
| `train_model.py` | PBPK pretraining and five-fold scaffold-based fine-tuning |
| `test_model.py` | External evaluation using the mean predictions of five fine-tuned models |
| `ckpts/pretrain/` | Pretrained weights and configuration |
| `ckpts/finetune/` | Five fine-tuned checkpoints and configuration |
| `data/` | Public pretraining data, external test data, and dataset documentation |
| `imgs/` | Workflow and model architecture figures |

## Public data

| File | Description | Records |
| --- | --- | ---: |
| `data/pk_vivo_pretrain_data.csv` | PBPK-simulated pretraining data | 141,400 |
| `data/pk_vivo_external_test_data.csv` | Processed external test set | 1,116 |
| `data/external_raw_data.csv` | Collected external records before conversion to the model input format | 7,598 |

Note: The PBPK-simulated pretraining data (data/pk_vivo_pretrain_data.csv, 141,400 records) is not hosted on GitHub due to file size. Please download it from Zenodo: https://zenodo.org/records/24917150. After download, place the file at data/pk_vivo_pretrain_data.csv.

The processed datasets contain `SMILES`, `Dose[mg/kg]`, and 45 target columns. Doses must be finite and positive; the dataset loader applies `log10` before dose encoding. Target values are already transformed, as indicated by the `lg` and `logit` column names. 

Experimental training data are not distributed because of confidentiality restrictions. The public data therefore support pretraining and external evaluation in principle, but do not reproduce the experimental fine-tuning dataset.

## Environment

Create a Conda environment with Python 3.11, then install the dependencies from the repository root:

```bash
conda create -n pkgraphgps python=3.11
conda activate pkgraphgps
python -m pip install -r requirment.txt
```
