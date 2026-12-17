# IDD Semantic Segmentation

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://iddproject-m6hnucawhe9xjwkappkfchk.streamlit.app)

Pixel-level semantic segmentation of Indian road scenes, trained on the **India Driving Dataset (IDD)**. Upload a driving photo in the web app and every pixel is labelled with one of 10 classes, with a class-distribution chart for the scene.

**Live demo:** <https://iddproject-m6hnucawhe9xjwkappkfchk.streamlit.app>

## Model

| | |
|---|---|
| Architecture | DeepLabV3+ (`segmentation-models-pytorch`) |
| Backbone | ResNet-50, self-supervised (SSL) pretrained weights |
| Input size | 512 × 512 |
| Classes | 10 |
| Loss | class-weighted cross-entropy + 0.5 × Dice |
| Optimizer | AdamW (lr 1e-4, weight decay 1e-4), polynomial LR decay |
| Metric | mean IoU (mIoU) |
| Dataset | [India Driving Dataset](https://idd.insaan.iiit.ac.in/) |

**Classes:** Road, Sidewalk, Pedestrian, Two-Wheeler, Large Vehicle, Animal, Traffic Sign, Building, Sky, Background.

IDD's original labels are mapped into these 10 classes, and the loss uses class weights to balance rare classes. Indian roads are harder than typical benchmarks such as Cityscapes: lane markings are often missing, road edges are unclear, and two-wheelers, animals and pedestrians share the road with cars.

## Project structure

```text
IDD_project/
├── notebooks/
│   └── project_final.ipynb   # data loading, training and evaluation
├── app.py                    # Streamlit web app
├── requirements.txt
└── README.md
```

## Model weights

The trained weights (`model_v2_epoch_10.pth`) are too large for GitHub. The app downloads them automatically from Google Drive with `gdown` on first run, so no manual step is needed.

## Run locally

```bash
git clone https://github.com/taherabed086/IDD_project.git
cd IDD_project
pip install -r requirements.txt
streamlit run app.py
```

The dataset is not included. To retrain, download IDD from the official site and follow `notebooks/project_final.ipynb`.
