# Sudometrics Sweat Pad Image Analysis

End-to-end computer vision and machine learning pipeline on 256 phone photos of a colour-changing sweat pad card (iPhone 12 and Nokia G22, left and right foot, five sessions). The images are not included in this repo.

## Pipeline
1. Exploratory data analysis
2. Card alignment with ArUco markers (Canny edge-detection fallback) and white balance
3. Pad segmentation by colour thresholding and contours
4. Colour features in RGB, HSV and Lab
5. Cross-device and cross-session statistics (t-tests, Kruskal-Wallis, PCA and t-SNE)
6. Random Forest, SVM (RBF) and KNN with cross-validation, plus ROC curves and feature importance
7. MobileNetV2 transfer-learning CNN (PyTorch) with Grad-CAM explanations

## Results (64-image test set)

| Task | Best model | Test accuracy |
|---|---|---|
| Device (iPhone 12 vs Nokia G22) | Random Forest / SVM | 1.000 |
| Foot side (left vs right) | SVM (RBF) | 0.938 (CV 0.906) |
| Device, CNN (validation) | MobileNetV2 | 0.969 |

The test set is small, so these figures are indicative only.

## Run

Notebook outputs are cleared. Place the exported images in a `Sudometrics scan exports` folder and run all cells (OpenCV, scikit-learn, PyTorch, torchvision).
