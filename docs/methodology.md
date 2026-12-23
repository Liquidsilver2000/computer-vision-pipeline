# Methodology

## Decision and scope

Computer Vision Pipeline explores whether a linear gradient classifier's clean-image performance survives partial occlusion of the same test images. All images are fictional procedural geometric shapes. Measurements describe only this synthetic corpus and do not estimate natural-image accuracy, customer value or deployment performance.

## Source-first generation

The default configuration is seed 42 and 1,200 grayscale images of 64×64 pixels. There are four classes: circle, square, triangle and cross. Each of 400 sources receives a class, source ID, center, size, rotation, brightness and occlusion parameters before three augmented variants are rendered. Variant transforms include small rotation, translation, size and brightness changes.

Variant zero is a clean, low-noise reference in every split. Variants one and two in train/validation may include rectangular source occlusion and stronger Gaussian noise. Test sources always render clean references with low noise and no random source occlusion. Shape edges are lightly Gaussian-smoothed. Noise is added after shape and source occlusion rendering, then pixels are clipped to `[0, 1]`. Metadata has no missing values.

Source-level splitting is stratified by class: 70% of each class's sources form train, 15% validation and 15% test. All three variants inherit the source's split. The default split therefore contains 840 train, 180 validation and 180 test images, with 45 test images per class. No individual augmented image is reassigned independently.

## Gradient features

For each image, Sobel filters estimate horizontal and vertical derivatives. Gradient magnitude is the Euclidean norm of the derivatives; orientation is unsigned and mapped to `[0, 180)` degrees. Each image is divided into 8×8 spatial cells of 8×8 pixels. Nine 20-degree orientation bins accumulate gradient magnitudes, yielding `8 × 8 × 9 = 576` features. Each complete feature vector is L2-normalized.

The same fixed transformation is applied to train, validation, clean test and occluded test images. Derivative and magnitude displays are normalized only for visualization; model features use the calculations above. The feature width is asserted in tests and displayed in the app.

## Validation-tuned linear classifier

The classifier is class-balanced stochastic gradient descent with log loss, implemented by `SGDClassifier`. StandardScaler and the classifier are fit only on training features and labels. Candidate alpha values 0.0001 and 0.001 are evaluated by validation macro F1; the higher validation score is selected, with smaller alpha preferred on an exact tie. Test data is never used for fitting or tuning.

The model represents each class score as a linear weighted sum of standardized gradient features. It does not explicitly model global shape topology, color or natural-image semantics. Once trained, it remains fixed for clean, occluded and baseline reporting. Clean predictions are cached with the model and feature inputs.

## Deterministic test corruption

The occlusion control ranges from 0 to 0.50 image-area fraction. For nonzero values, a square with side `round(sqrt(fraction) × 64)` is placed at a deterministic in-frame position using corruption seed 2025. Its fill intensity is sampled uniformly from 0.02 to 0.12. Fraction is the approximate rectangle area, not the exact fraction of foreground shape pixels hidden.

The corruption function always returns a copy. Zero corruption is also a copied, byte-identical array. The clean test array is checked after corruption and prediction; source IDs, image IDs, labels and clean predictions do not change. Occluded features and predictions are recomputed without model refitting.

## Metrics and baseline

- **Accuracy:** correct predictions ÷ all test images.
- **Precision for a class:** true positives ÷ all predictions of that class.
- **Recall for a class:** true positives ÷ all actual images of that class.
- **F1 for a class:** harmonic mean of its precision and recall.
- **Macro F1:** unweighted mean of the four class F1 scores.
- **Errors:** number of incorrect predictions.
- **New error after occlusion:** clean prediction is correct and occluded prediction is incorrect.
- **Confusion matrix:** rows are true classes, columns predicted classes; text shows count and row share.
- **Recall change:** occluded recall minus clean recall for the same true class.

The majority baseline predicts the most frequent training class for every test image. It is evaluated on the identical test labels. With balanced default test classes, its accuracy is 0.25 and macro F1 is 0.10.

## Limitations and edge cases

Procedural shapes are substantially simpler than natural images. Local oriented gradients discard some global structure, which can produce weak class recall even when aggregate performance exceeds the baseline. Occlusion can remove discriminative edges, add a spurious rectangle, or leave predictions unchanged. A low occlusion fraction may affect few foreground pixels if placement misses the shape. Aggregate metrics always use all test images; class/error filters affect only the table and CSV. Empty filters produce an explicit empty state.
