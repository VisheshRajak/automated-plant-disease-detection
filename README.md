# Automated Plant Disease Detection

A Python image classification project for identifying PlantVillage leaf classes. It includes a baseline CNN, EfficientNet B0 transfer learning, evaluation, Grad-CAM and a Streamlit application.

The included checkpoint is a demonstration trained on 2,952 images across 15 classes. Its held-out subset accuracy was 94.59 percent. See REPORT.md for limitations and results. Start the app directly after installing dependencies to try it.

## Setup

Use Python 3.11 in a fresh virtual environment. Run these commands from this folder in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe prepare.py --zip "path\to\archive (2).zip" --out data
& .\.venv\Scripts\python.exe train.py --data data/PlantVillage --epochs 8
& .\.venv\Scripts\python.exe evaluate.py --data data/PlantVillage
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

For macOS or Linux use the environment's `bin/python`. The first EfficientNet run downloads ImageNet weights. GPU training uses CUDA when available. Install a matching PyTorch CUDA build if needed. CPU training can take considerable time.

## Baseline experiment

```powershell
& .\.venv\Scripts\python.exe train.py --data data/PlantVillage --architecture baseline --out models/baseline.pt
& .\.venv\Scripts\python.exe evaluate.py --data data/PlantVillage --model models/baseline.pt --out results/baseline
```

Upload a JPG or PNG and select Analyze leaf, or choose Try a sample leaf. The app loads models/efficientnet.pt. To use another compatible checkpoint, copy it to that location. The heatmap is optional. Confidence is a softmax score and is not a calibrated probability of disease. Use images of a single leaf with good lighting.

## Outputs

Training writes the best validation checkpoint and a split manifest beside it. Evaluation uses the held-out test indices and saves `metrics.json` and `confusion_matrix.png`. Keep the checkpoint and matching split manifest together. The app only needs the checkpoint. The dataset is supplied separately and is not copied into this source folder.

To reproduce the supplied demonstration evaluation, extract the same subset and run evaluation.

```powershell
& .\.venv\Scripts\python.exe make_demo_subset.py --zip "path\to\archive (2).zip" --out demo_data
& .\.venv\Scripts\python.exe evaluate.py --data demo_data --out results/reproduced
```

Generate a heatmap for any image with `python visualize.py --image path/to/leaf.jpg`. The archive contains a nested copy of the collection. Preparation uses the 15 outer class folders.

## Cloud deployment

For a Streamlit-compatible host, upload the source and a trained checkpoint using the host's supported model storage. Set the working directory to this folder, install requirements and run `streamlit run app.py --server.address 0.0.0.0`. Include models/efficientnet.pt and assets/sample.jpg in the deployed repository. Use the host's assigned port if required. Check resource limits and model file size limits before publishing. No public deployment is configured automatically.

## References

- [PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- [EfficientNet in torchvision](https://pytorch.org/vision/stable/models/efficientnet.html)
- [Streamlit documentation](https://docs.streamlit.io/)

See REPORT.md for methodology, limitations and proposed milestones.


