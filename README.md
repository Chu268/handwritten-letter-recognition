# Handwritten Letter Recognition with CNNs

Classify 26 handwritten letters using convolutional neural networks and test whether augmentation improves generalisation.

## Approach

Compared CNN architectures and offline versus online augmentation, then retrained the selected CNN before evaluating it on the test set.

## Findings

- Full offline augmentation reached **94.60% validation accuracy** and was selected for the final retraining run.
- The retrained model achieved **94.99% test accuracy** with **0.1581 test loss**.
- The final confusion matrix shows where remaining errors were concentrated across letters, beyond the single accuracy figure.

## Explore the notebook

Open [handwritten-letter-recognition.ipynb](./handwritten-letter-recognition.ipynb) to read the analysis and see the saved results.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

The notebook expects `emnist-letters.csv` beside it, with no header and the class label in the first column followed by pixels. The [NIST EMNIST page](https://www.nist.gov/itl/products-and-services/emnist-dataset) documents the Letters split. The training CSV is supplied separately.

## Saved visual results

![Output from the project notebook](./handwritten-letter-samples.webp)

- [Additional saved figure](./result-39.webp)
- [Additional saved figure](./result-190.webp)
