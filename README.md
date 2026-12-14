# FiberClassification

Fabric type classification using an Xception backbone pretrained on ImageNet with a class-based ensemble head, re-implemented from FabricNet [1].

## Dataset
- 1,368 images, 7 classes: Artificial leather, Felt, Fleece, Polyester, Velvet, Viscose, Wool
- Public fabric dataset [2] (class-imbalanced)

## Method
- **Preprocessing:** resize to 128×128, label encoding, one-hot vectors
- **Split:** stratified 80% train / 10% validation / 10% test (9-fold CV on the train/val portion)
- **Model:** Xception (ImageNet weights, truncated to 8×8×728 features)
- **Training:** Adam (lr 1e-4), categorical cross-entropy, batch size 32, up to 25 epochs, early stopping (patience 5)

## Results
![alt text](image.png)
| Metric | Value |
|---|---|
| Test accuracy | 0.93 |
| Macro F1 | 0.82 |
| Weighted F1 | 0.93 |

**Training and validation loss**

![Loss curves](images/loss.png)

**Confusion matrix**

![Confusion matrix](images/confusionmatrix.png)

## Limitations
- Strong class imbalance. Felt was never predicted correctly (2 test images).
- Small test set (136 images), so per-class scores for rare classes are unreliable.
- Possible sample-level leakage between train and test splits has not been ruled out.

## Setup
```bash
pip install tensorflow scikit-learn opencv-python pillow matplotlib seaborn
```
1. Place the dataset in `Fabrics/`
2. Open and run `model.ipynb`

## References
[1] Ohi, A.Q., Mridha, M.F., Hamid, Md.A., Monowar, M.M., Kateb, F.A., 2021. FabricNet: A Fiber Recognition Architecture Using Ensemble ConvNets. IEEE Access 9, 13224–13236. https://doi.org/10.1109/ACCESS.2021.3051980

[2] C. Kampouris, S. Zafeiriou, A. Ghosh, S. Malassiotis, Fine-grained material classification using micro-geometry and reflectance, 14th European Conference on Computer Vision, Amsterdam, 2016
