# MAARS

 Official repository for Multimodal AI for ventricular Arrhythmia Risk Stratification (MAARS): accurate prediction of arrhythmic death events using multimodal medical data. This project is primarily developed with Hypertrophic Cardiomyopathy patients' data.

## Get Started
### Environment
Conda enviroment file `ENV.yml` is provided. To reproduce an environment:
```bash
conda env create -f ENV.yml
```

### Configurations
Project configurations can be set up in a seperate file, e.g. ([`cfg.txt`](src/cfg.txt)), and loaded while running the project with
```
python main.py @cfg.txt
```

### Data Loading and Transforms
Processed cardiac MRI data stored in `.pickle` files as [`HeartVolume`](src/lib/heart_volume) class data. Electronic health records (EHR) are tablular data stored in `.csv`. These data are loaded to compose the input dataset ([`heartdataset.py`](src/lib/datasets/heartdataset.py)). Once loaded, each MRI will be a 3D tensor, and each entry of the EHR will a 1D tensor.

*TBA...*

### Model Weights
Trained model weights can be found in [weights](weights). Guides for using the weights are in active development...
