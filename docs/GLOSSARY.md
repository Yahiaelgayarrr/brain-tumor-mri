# Glossary (plain words)

| Term | Meaning |
|---|---|
| Accuracy | Share of all predictions that are correct. |
| Augmentation | Making extra training views of real images (small rotations, flips, brightness changes) so the model generalizes. |
| Axial / coronal / sagittal | The three ways to slice the head: top-down, front-facing, side-facing. |
| Balanced accuracy | Average of the per-class recalls; fair when classes have different sizes. |
| Baseline | A simple model used as a yardstick, so we can see what the complex model really adds. |
| Bootstrap confidence interval | Re-sample the test set many times and recompute the metric, to see how much it could move by chance. |
| Calibration | Whether a model's confidence matches how often it is actually right. |
| Class weights | Making mistakes on rare classes cost more in the loss, so the model doesn't ignore them. |
| Clean test set | Test images with no near-copy (tier 1) or look-alike (tier 2) in the training data. |
| Confusion matrix | Table of true class vs predicted class; shows which classes get mixed up. |
| Contour crop | Cutting the image to the brain's outline to remove black margins and size differences. |
| Cross-validation (k-fold) | Split training data into k parts, train k times, each time validating on a different part. |
| Data leakage | Information from the test data sneaking into training, making scores look better than reality. |
| Dice coefficient | Overlap between predicted and true mask: 2 × overlap / (size of both); 1 = perfect. |
| Dihedral transforms | The 8 flips/rotations of a square image; used to catch mirrored or rotated duplicates. |
| Duplicate cluster | A group of images that are copies or near-copies of each other. |
| Early stopping | Stop training when validation stops improving, to avoid memorizing the training set. |
| ECE (expected calibration error) | Average gap between confidence and actual accuracy; lower is better. |
| Encoder (pretrained) | The feature-extracting half of a network, first trained on ImageNet, reused for our task. |
| Energy inside mask | Share of a heatmap's total "heat" that falls inside the tumor mask. |
| Epoch | One full pass over the training data. |
| F1 score | Harmonic mean of precision and recall; high only if both are high. |
| Fine-tuning | Continuing to train a pretrained model on our data. |
| Grad-CAM | A heatmap showing which image regions most influenced a CNN's decision. |
| Group k-fold | Cross-validation that keeps every group (e.g., a duplicate cluster) inside one fold. |
| IoU (Intersection over Union) | Overlap ÷ union of predicted and true masks; stricter than Dice. |
| IQR rule | Flag values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR as outliers. |
| Isolation Forest | An outlier detector that isolates unusual rows with random splits; rare rows isolate fast. |
| Label noise | Wrong labels in the dataset. |
| Learning curve | Plot of performance vs epochs or training-set size; reveals over- or underfitting. |
| Macro average | Average a metric over classes, each class counting equally. |
| Mixed precision (AMP) | Using 16-bit numbers where safe to train faster with less GPU memory. |
| NCC (normalized cross-correlation) | A pixel-similarity score from −1 to 1; ≥ 0.98 means "practically the same image". |
| Overfitting | The model memorizes training data and does worse on new data. |
| Patient leakage | Different slices of the same patient appearing in both training and test. |
| Pointing game | Does the hottest point of the heatmap fall inside the true tumor? Hit rate over images. |
| Precision | Of everything predicted as class X, the share that really is X. |
| Radiological convention | In displayed MRI, the image's left side is the patient's right side. |
| Recall / sensitivity | Of all real class-X cases, the share the model found. For tumors: how many we catch. |
| ROC-AUC | Probability the model ranks a random positive above a random negative; 0.5 = chance. |
| Seed | A fixed starting number for randomness so runs can be repeated exactly. |
| Segmentation mask | A pixel-by-pixel map marking which pixels are tumor. |
| Shortcut learning | A model using an irrelevant clue (image size, source) instead of the real signal. |
| Shortcut probe | A model given only non-anatomical features; if it scores well, the data contains a shortcut. |
| SMOTE / ADASYN | Create synthetic minority samples by interpolating between neighbours; valid for tabular data. |
| Specificity | Of all real no-tumor cases, the share correctly called no-tumor. |
| Stratification | Keeping class proportions the same in every split. |
| T1-CE | T1-weighted MRI with contrast agent; tumors with broken blood–brain barrier light up. |
| Temperature scaling | Dividing logits by one number T (fitted on validation) to fix over- or under-confidence. |
| Test isolation | The test set is used once, at the end, for nothing but measuring. |
| Threshold (decision) | The probability cut-off above which we say "tumor". |
| Transfer learning | Starting from a model trained on another task (ImageNet) instead of from scratch. |
| U-Net | An encoder–decoder network with skip connections, standard for medical segmentation. |
| Union-find | A simple algorithm to merge pairwise "same" links into groups (clusters). |
| Weight decay (L2) | A penalty on large weights that discourages overfitting. |
| Z-score | How many standard deviations a value is from the mean; > 3 is unusual. |
