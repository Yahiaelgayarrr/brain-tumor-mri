# Glossary (plain words)

| Term | Meaning |
|---|---|
| A15 | The Director's amendment of 2026-11-27 that replaced the pre-registered threshold rule by "tumor if calibrated P(tumor) ≥ 0.5", decided on validation before any test run. |
| Ablation | Removing one part of the recipe (for example augmentation) to measure what it contributed. |
| Accuracy | Share of all predictions that are correct. |
| AdamW | The optimizer used to update the weights; it applies weight decay separately from the gradient step. |
| ADASYN | Like SMOTE but makes more synthetic rows where the minority class is hardest to separate; used here only on tabular probe features. |
| Annotation agreement | How closely two annotators' masks agree on the very same image (Dice 0.978 on 29 exact-duplicate pairs); an upper reference for what a segmentation model can be expected to reach, not a model result. |
| AppTest | Streamlit's way to run the app script without a browser so that a test can read and click its widgets. |
| Argmax decision | Choosing the class with the highest probability; no threshold involved. |
| Attestation | A signed statement, here by GitHub Actions, that ties an image digest to the repository and workflow that built it. |
| Augmentation | Making extra training views of real images (small rotations, flips, brightness changes) so the model generalizes. |
| Axial / coronal / sagittal | The three ways to slice the head: top-down, front-facing, side-facing. |
| Backbone | The main feature-extracting network (here EfficientNet-B0 or ResNet50) under a small classification layer. |
| Background zeroing | Setting every pixel more than 10 px outside the head outline to exactly 0, so the black frame carries no trace of the source scanner or JPEG pipeline (and no tumor pixel is ever touched). |
| Balanced accuracy | Average of the per-class recalls; fair when classes have different sizes. |
| Baseline | A simple model used as a yardstick, so we can see what the complex model really adds. |
| Baseline ladder | Models ordered from trivial to complex (majority, probes, logistic regression, small CNN, final CNN) to show what each step adds. |
| BCE (binary cross-entropy) | A loss that scores each pixel's tumor probability on its own and averages over all pixels. |
| bf16 (bfloat16) | A 16-bit number format with the range of 32-bit but fewer digits of precision; the classifier was evaluated in it. |
| Bit-exact | Two results with no difference at all, down to the last bit. |
| Bootstrap confidence interval | Re-sample the test set many times and recompute the metric, to see how much it could move by chance. |
| Bounding-box IoU (bbox IoU) | Overlap divided by union of the smallest upright rectangles around two masks. |
| Bright-bone-ring score | Share of pixels ≥ 230 in a 12-px band just inside the head outline; a CT skull is a bright closed ring (score near 1), an MRI head is not. |
| Calibration | Whether a model's confidence matches how often it is actually right. |
| Catch rate | The share of missed tumors that the guard flags; here it holds by construction for the tested turns and flips. |
| CD (continuous delivery) | Automatically turning a change that passed the checks into a published, versioned artifact. |
| Centre-point / Gaussian / uniform baseline | Three guesses that never look at the model: the centre pixel of the head mask, a soft blob centred there, and weight spread evenly over the head; a heatmap is only informative where it beats them. |
| Centroid | The average position of all pixels of a region. |
| Chroma subsampling | How much colour detail a JPEG keeps compared with brightness (4:4:4 = full, 4:2:0 = a quarter); an export setting that can identify the source of a file. |
| CI (continuous integration) | Automatically building and checking every change on a clean machine. |
| Class standardization | Re-weighting each set's per-class scores to one common class mix, to separate "more hard cases" from "same cases scored lower". |
| Class weights | Making mistakes on rare classes cost more in the loss, so the model doesn't ignore them. |
| Class-blind screen | Looking for CT images using only image scores (ring score, similarity to confirmed CT), never the class label, so the search cannot be steered by which class we hope to find. |
| Class-weighted cross-entropy | The standard classification loss with mistakes on rare classes counted more. |
| Classifier gate | The rule that the segmenter's mask is shown only when the classifier says there is a tumor. |
| Clean test set | Test images with no near-copy (tier 1) or look-alike (tier 2) in the training data. |
| Clean-t1 / clean-t2 | Reported rows of the official test, final definitions: clean-t1 = non-excluded official-test images whose tier-1 (NCC) cluster contains no official-train image; clean-t2 = non-excluded images whose split group over all 6,000 images (NCC plus tier-2) contains no official-train image, so clean-t2 ⊆ clean-t1 (D-007, D-018). |
| Closure rule | The stopping rule of the CT screen (A11): keep reviewing the next highest-scoring unreviewed candidates in rounds of at least 50 until a round finds 0 new CT (rounds found 45, 18, 0). |
| Cluster bootstrap | A bootstrap that resamples whole split groups instead of single images, because images in one group are not independent; gives honest, wider confidence intervals. |
| CodeQL | GitHub's static analysis that searches source code and workflows for security flaws without running them. |
| Cold model load | The time to load the models in a new process, paid once before the first result. |
| Compute capability | The version number of a GPU's hardware generation; the software must include kernels for it. |
| Concentration index | Mean gain of P(no tumor) divided by mean loss of P(true class) after a transform; 1/3 would mean the loss spreads evenly over the other three classes, near 1 that it goes to "no tumor". |
| Confusion matrix | Table of true class vs predicted class; shows which classes get mixed up. |
| Connected component | One blob of touching predicted pixels. |
| Constraints file | A list of exact package versions that limits what an install may pick, without itself asking for any package. |
| Container image | A packaged file system with the program and everything it needs, which runs the same on any machine with a container engine. |
| Contour crop | Cutting the image to the brain's outline to remove black margins and size differences. |
| Cosine schedule with warm-up | The learning rate starts near zero, rises for one epoch, then falls smoothly like a cosine curve. |
| Cramér's V | A 0–1 score for how strongly two categorical variables are associated (0 = independent); we use it for file property vs class. |
| Crop box | The rectangle around the head that preprocessing cuts out of the original image; it is kept so results can be mapped back. |
| Cross-fitted ECE | ECE measured on rows that were not used to fit the temperature, as an honesty check. |
| Cross-validation (k-fold) | Split training data into k parts, train k times, each time validating on a different part. |
| cuDNN batch-shape numerics | The GPU library picks its 16-bit convolution routine from the batch shape, so identical pixels can give slightly different numbers at different batch sizes. |
| CVE | The public identifier of one known vulnerability. |
| Data leakage | Information from the test data sneaking into training, making scores look better than reality. |
| Decision rule | The recipe that turns probabilities into one answer (argmax, or a tumor threshold followed by the best tumor type). |
| Degenerate resample | A bootstrap draw in which a metric is undefined, for example because a class was not drawn. |
| Dependabot | A GitHub service that reports vulnerable dependencies and proposes version updates as pull requests. |
| Determinism flags | Settings that make PyTorch and cuDNN prefer algorithms that give the same result on every run. |
| Dev folds | The 3,920 images left after the internal-test is removed, split into 5 grouped, class-stratified folds (`folds.csv`); fold 0 is the selection fold and all training and validation use them. |
| Dice coefficient | Overlap between predicted and true mask: 2 × overlap / (size of both); 1 = perfect. |
| Dice loss | A loss that falls as the predicted and true tumor areas overlap more, so the large background cannot dominate it. |
| Dihedral transforms | The 8 flips/rotations of a square image; used to catch mirrored or rotated duplicates. |
| Downscale augmentation | A training-only augmentation that shrinks an image to 50–100% of its size and scales it back up (probability 0.4), so the model cannot rely on the original resolution. |
| Dropout | Randomly switching off some features during training so the model cannot lean on any single one. |
| Duplicate cluster | A group of images that are copies or near-copies of each other. |
| Early stopping | Stop training when validation stops improving, to avoid memorizing the training set. |
| ECE (expected calibration error) | Average gap between confidence and actual accuracy; lower is better. |
| EfficientNet-B0 / ResNet50 | Two standard pretrained image networks; B0 is the small one, ResNet50 the larger one (parameter counts in `p3_backbone_comparison.json`). |
| Empty mask | An all-zero mask we generate for a no-tumor image; our addition, not a BRISC label. |
| Encoder (pretrained) | The feature-extracting half of a network, first trained on ImageNet, reused for our task. |
| End-to-end pipeline | The classifier and the segmenter run one after the other and judged together, as a user would see them. |
| Energy inside mask | Share of a heatmap's total "heat" that falls inside the tumor mask. |
| Epoch | One full pass over the training data. |
| Equivalent radius (r_eq) | The radius of a circle with the same area as the head mask; used to measure distances independently of head size. |
| Evaluated-batch mode | Running one uploaded image inside a batch of the size the evaluation used, so the arithmetic matches (A22). |
| Evaluation gate | The code that lets a model see a test set only with --final, and logs it, once. |
| Exception E-P7 | The written permission to run the frozen models on the test sets again, only to compare with the saved outputs. |
| F1 score | Harmonic mean of precision and recall; high only if both are high. |
| False mask | Any predicted tumor area on an image that has no tumor. |
| False-warning rate | The share of images without tumor, correctly answered "no tumor", that still get the missed-tumor warning. |
| Fine-tuning | Continuing to train a pretrained model on our data. |
| Fresh clone | A new copy of the repository with a new environment and no files left over from earlier work. |
| Fully correct | A tumor image with both the right tumor type and a mask with Dice of at least 0.5. |
| GHCR | GitHub Container Registry, where the container image is published. |
| Golden file | A stored answer file that the outputs for fixed inputs are compared with, within tolerances. |
| Grad-CAM | A heatmap showing which image regions most influenced a CNN's decision. |
| Group k-fold | Cross-validation that keeps every group (e.g., a duplicate cluster) inside one fold. |
| Grouped cross-validation (StratifiedGroupKFold) | Cross-validation that keeps every group (e.g. a duplicate cluster) in one fold while keeping class shares similar across folds. |
| Head-edge ring | The pixels inside the head mask that lie close to its boundary; the rest of the mask is the head interior and everything outside is zeroed background. |
| Image digest | The sha256 of an image manifest; pulling by digest gives exactly that build, while a tag can move. |
| Internal-test | The hold-out carved from official train (979 images, one grouped fold), grouped so no copy or neighbouring slice crosses it; the headline test set, never read for any fitting or probing (D-018). |
| Inverse mapping | Moving a mask or heat map from the 256×256 model input back onto the uploaded image. |
| IoU (Intersection over Union) | Overlap ÷ union of predicted and true masks; stricter than Dice. |
| IQR rule | Flag values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR as outliers. |
| Isolation Forest | An outlier detector that isolates unusual rows with random splits; rare rows isolate fast. |
| Label conflict | The same picture stored under two different tumor labels (we found 3 pairs, 6 images); excluded from training and clean sets. |
| Label noise | Wrong labels in the dataset. |
| Label smoothing | Training towards targets slightly below 100% so the model does not become over-certain. |
| Learning curve | Plot of performance vs epochs or training-set size; reveals over- or underfitting. |
| Least privilege | Giving a program or job only the rights it needs. |
| Loss ablation | Training the same recipe with only the loss changed, to see what that part contributes. |
| Macro average | Average a metric over classes, each class counting equally. |
| Macro-F1 | The unweighted average of the per-class F1 scores. |
| Majority baseline | Always predicting the most frequent training class; the floor any model must beat. |
| MCAR | Missing completely at random: which cells are missing does not depend on any value; used in our imputation demonstration. |
| Memorization benefit | Extra score a model gets on test images because near-copies of them were in its training data. |
| Midline band | A strip around the head's vertical centre line (±0.10 of its width) in which a tumor's side is called "midline". |
| Min-area filter | Post-processing that deletes predicted blobs smaller than a set number of pixels. |
| Mirror | A second place holding the same files, here a public Hugging Face repository for the model weights. |
| Mixed precision | Doing parts of the arithmetic with 16-bit numbers to save memory and time. |
| Mixed precision (AMP) | Using 16-bit numbers where safe to train faster with less GPU memory. |
| Model contract | A test that the released models still give the agreed outputs and guard behaviour on synthetic inputs. |
| Multi-stage build | A container build in several steps, where only the finished files are copied into the image that runs. |
| NCC (normalized cross-correlation) | A pixel-similarity score from −1 to 1; ≥ 0.98 means "practically the same image". |
| Near-duplicate | A picture that is the same image after a flip, rescale or re-save (NCC ≥ 0.98), as opposed to a similar-looking neighbouring slice. |
| Normalized RMSE | Root-mean-square error of imputed values divided by the feature's spread; about 1 means no better than guessing a constant. |
| OpenSSF Scorecard | An automated score of a repository's supply-chain security practices, one check at a time. |
| Orientation shortcut | A model using which way up a picture is as a hint for its label, because one class was often stored rotated or inverted. |
| Orientation-sensitivity note | Information shown on a "tumor" answer when some rotation of the image changes the answer or the type. |
| Overfitting | The model memorizes training data and does worse on new data. |
| Parity | The new code reproduces the outputs of the evaluated code within a stated tolerance. |
| Patience (early stopping) | How many epochs without improvement are allowed before training stops. |
| Patient leakage | Different slices of the same patient appearing in both training and test. |
| Per-image vs pooled IoU | Per-image averages one IoU per image; pooled sums all overlap and union pixels first and divides once. |
| Pinned version / revision | A fixed package version or repository commit, so a later download gives the same thing. |
| Pixel imbalance | Tumor pixels are a tiny share of each image (61.5 background pixels per tumor pixel on train tumor images), so plain pixel accuracy is misleading. |
| Pointing game | Does the hottest point of the heatmap fall inside the true tumor? Hit rate over images. |
| Policy-as-code | A project rule written as a program that fails the build when the rule is broken. |
| Post-hoc exploratory | An analysis thought of after the test results were seen; it describes and proves nothing, and changes no choice. |
| Post-processing | Fixed edits to a model's output after it has run, here removing very small blobs. |
| PR-AUC | Area under the precision-recall curve; summarizes the trade-off between missed cases and false alarms. |
| Pre-registered rule | A decision rule written down before the results are seen, so it cannot be bent to them. |
| Precision | Of everything predicted as class X, the share that really is X. |
| Provenance | A record of how an artifact was built: source commit, build arguments and builder. |
| Quantization table | The table of numbers a JPEG encoder uses to decide how much detail to discard; different software writes different tables. |
| Radiological convention | In displayed MRI, the image's left side is the patient's right side. |
| Recall / sensitivity | Of all real class-X cases, the share the model found. For tumors: how many we catch. |
| Regularization ablation | Comparing training with and without a regularizer (here augmentation) to see its effect on overfitting. |
| Release asset | A file attached to a tagged version on GitHub, outside git history. |
| Reliability diagram | A plot of accuracy against confidence; a calibrated model lies on the diagonal. |
| Replication | Reaching the same conclusion with new data or an independent implementation; not done in this project. |
| Reproducibility | Getting the same results again from the same code, data and settings. |
| Residual shortcut | A shortcut we measured and could not remove without damaging the pixels (the resolution fingerprint); it is reported, given a baseline row and a counterfactual test, not hidden. |
| Resolution counterfactual (A1 / A2) | A test that re-renders a tumor image as if its original crop had been as small as the typical no-tumor crop (344 px; variant A1, A2 = plus a JPEG round trip) and checks whether the model's prediction moves toward "no tumor". |
| Resolution fingerprint | The original size of an image leaves a trace after resizing to 256² (the resize scale), and no-tumor images were originally smaller; a scale-only probe reaches 0.80 balanced accuracy on tumor vs no-tumor. |
| ROC-AUC | Probability the model ranks a random positive above a random negative; 0.5 = chance. |
| Rotation counterfactual | Turning or flipping the same image, predicting again and seeing where the probability moves; no labels are changed and nothing is trained. |
| Ruleset (branch protection) | Repository rules that, for example, require a pull request and a passing check before `main` changes. |
| SBOM | Software bill of materials: the list of packages inside an artifact, here in the SPDX format. |
| Seed | A fixed starting number for randomness so runs can be repeated exactly. |
| Seed replicate | A repeat of a run with the same seed; identical outputs show the training is deterministic. |
| Seed variance | How much a result changes when only the random seed changes. |
| Segmentation mask | A pixel-by-pixel map marking which pixels are tumor. |
| SHA pinning | Naming a CI action or base image by the hash of its content, so that moving a tag cannot change what runs. |
| sha256 checksum | A fingerprint of a file's bytes; any change to the file changes it. |
| Shortcut learning | A model using an irrelevant clue (image size, source) instead of the real signal. |
| Shortcut probe | A model given only non-anatomical features; if it scores well, the data contains a shortcut. |
| Sigmoid threshold | The probability above which a pixel is called tumor. |
| Size tertile | One of three equal-count groups of tumors by mask area: small, medium, large. |
| Smoke test | A short test that starts the built artifact and checks that its basic behaviour and restrictions hold. |
| SMOTE / ADASYN | Create synthetic minority samples by interpolating between neighbours; valid for tabular data. |
| Source archive | A zip of the tracked files of one tagged version, without data or weights. |
| Source-trace probe (A12) | The probe that decides whether the processed images still reveal their source: a simple model sees only the black background and the 8-px JPEG block grid at the image's own resolution; criterion (A12) ≤ 0.65 binary and ≤ 0.40 four-class balanced accuracy. |
| Specificity | Of all real no-tumor cases, the share correctly called no-tumor. |
| Split group | A set of images that must stay on the same side of every split because they are copies or neighbouring slices (union-find over similarity links); `split_group` is built on the official-train graph and used for splitting, `split_group_all` on all 6,000 images and used only to define clean-t2. Groups are cautious clusters, not patients. |
| Stratification | Keeping class proportions the same in every split. |
| Supply chain (software) | Everything that goes into a build, such as packages, actions, base images and tools, any of which could be tampered with. |
| T1-CE | T1-weighted MRI with contrast agent; tumors with broken blood–brain barrier light up. |
| Temperature scaling | Dividing logits by one number T (fitted on validation) to fix over- or under-confidence. |
| Test isolation | The test set is used once, at the end, for nothing but measuring. |
| Test-set evaluation log | The table in 03_EXPERIMENTS with one row for every time a model was scored on a test set. |
| Threshold (decision) | The probability cut-off above which we say "tumor". |
| Tier-1 / tier-2 cluster | Tier 1 = pixel-level near-duplicate groups (NCC on 64×64); tier 2 = look-alikes found with frozen ResNet50 embeddings (centered cosine ≥ 0.87), added to the split groups in P2. |
| Tier-2 centered cosine | Cosine similarity of frozen ResNet50 image embeddings after subtracting the official-train mean embedding; centering removes the shared "is an MRI" component so only real look-alikes score high. |
| Tolerance band | The largest difference accepted between a reproduced and an original value, fixed before comparing. |
| Train–validation gap | Training score minus validation score; a large gap means overfitting. |
| Transfer learning | Starting from a model trained on another task (ImageNet) instead of from scratch. |
| U-Net | An encoder–decoder network with skip connections, standard for medical segmentation. |
| Uncertainty notice | The message shown when the highest class probability is below the limit. |
| Union-find | A simple algorithm to merge pairwise "same" links into groups (clusters); see also *union-find bridge*. |
| Union-find bridge | An excluded or dropped image that stays in the similarity graph so it can still link two images that would otherwise land in different groups. |
| Useful localization | The share of tumor images whose mask has Dice of at least 0.5 with the true mask. |
| Virtual environment | A folder holding one project's own Python packages. |
| Weight decay (L2) | A penalty on large weights that discourages overfitting. |
| Weighted mIoU | Per-class mean IoU averaged with the number of test images of each class as weights. |
| Weighted sampler | Drawing images of rare classes more often so each epoch is balanced. |
| Wilson interval | A 95% range for a share that stays usable when the count is 0 or all. |
| Z-score | How many standard deviations a value is from the mean; > 3 is unusual. |
| Zero-preserving augmentation | Brightness and contrast changes (and the downscale) are undone on pixels that were exactly 0 after the geometric step, so the zeroed background stays exactly 0 and cannot become a new cue. |
