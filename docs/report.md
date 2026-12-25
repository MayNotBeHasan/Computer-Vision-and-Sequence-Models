# Week 3 report

## Fashion item recognition

Fashion-MNIST contains 28 by 28 grayscale images in ten clothing categories. The loader converts images into tensors with shape batch by channel by height by width and scales pixel values to 0–1. A stratified split reserves 5,000 training images for validation. The official 10,000 test images are held out.

The fully connected baseline flattens each image and uses two ReLU hidden layers. The CNN uses two padded convolutions, ReLU activations and max pooling before a dense classifier. A convolution applies a learned filter across nearby pixels. Padding preserves spatial size at each convolution, while pooling reduces the feature-map dimensions.

Both models use Adam and cross-entropy for 12 epochs. The checkpoint with the highest validation accuracy is evaluated on the test set. The comparison uses the same split and training schedule.

| Model | Best validation accuracy | Test accuracy | Test loss |
|---|---:|---:|---:|
| Fully connected | 89.68% | 88.27% | 0.3341 |
| CNN | 92.62% | 90.99% | 0.2505 |

The CNN improved test accuracy by 2.72 percentage points in this run. Its shared filters preserve local spatial structure, which can help distinguish clothing shapes.

![Training and validation curves](../artifacts/classification-curves.png)

![Prediction gallery](../artifacts/prediction-gallery.png)

![Confusion matrix](../artifacts/confusion.png)

## Classification errors

![First ten CNN test errors](../artifacts/classification-errors.png)

The error gallery uses the first ten misclassified test images in dataset order. The examples and discussion below are based on the saved CNN checkpoint.

| Test index | Actual | Predicted | Possible visual explanation |
|---:|---|---|---|
| 12 | Sneaker | Sandal | The low side profile makes the upper shoe difficult to distinguish. |
| 23 | Ankle boot | Sandal | The bright sole and open-looking upper resemble a sandal in the small image. |
| 25 | Coat | Pullover | The dark torso and long sleeves resemble a pullover. |
| 26 | Shirt | Coat | The long sleeves and straight body give the shirt a coat-like outline. |
| 29 | Dress | Coat | The elongated silhouette resembles a coat at this resolution. |

These are possible interpretations of the images. They do not establish which features caused the predictions.

## Sequence modeling

A recurrent neural network updates a hidden state as it processes a sequence. Gradients can shrink or grow across many steps, making long-range learning difficult. LSTMs use a cell state and gates that control information flow. GRUs use update and reset gates with a simpler state structure.

The IMDB model embeds word indices and processes up to 96 tokens with an LSTM. It uses the final non-padding state to predict a positive or negative sentiment score. The training set is split for validation and the original test set is held out.

The best validation accuracy was 82.84%. Test accuracy was 83.84%, with cross-entropy 0.4163. The test confusion matrix has 10,774 true negatives, 1,726 false positives, 2,315 false negatives and 10,185 true positives.

The character model learns to predict the next character from a sequence of Shakespeare text. Training uses a contiguous 90/10 text split, randomly sampled training windows and gradient clipping. Sampling divides logits by temperature before applying softmax. Lower temperatures concentrate probability on fewer characters, while higher temperatures increase variation.

The character LSTM trained for 12,000 updates. The best sampled validation cross-entropy was 1.6303, corresponding to perplexity 5.105. The saved model produces varied text, including occasional invented words and grammatical errors. The notebook compares three temperatures using the same sampling seed.

![Character learning curve](../artifacts/character-loss.png)

## Denoising autoencoder

An autoencoder compresses an input into a latent representation and reconstructs it through a decoder. The denoising model receives Gaussian-corrupted Fashion-MNIST images and learns to reconstruct clean targets with mean squared error. Reconstruction error can also be used as an anomaly score when a suitable reference distribution and threshold are available.

With noise standard deviation 0.4 and clipping to 0–1, the test noisy-input MSE was 0.08482. The reconstruction MSE was 0.01621.

![Clean, noisy and reconstructed images](../artifacts/denoising-gallery.png)

## Generative adversarial network

The generator maps random noise to an image. The discriminator learns to distinguish real images from generated ones. The generator updates to make its output more convincing to the discriminator. The two losses can oscillate and do not directly measure image quality.

After 15 epochs, the discriminator and generator losses were 0.3092 and 2.5403 respectively. The fixed-noise gallery includes recognizable strokes alongside noisy or ambiguous samples.

![Generated digit samples](../artifacts/gan-samples.png)

## Results and limitations

Measured metrics are recorded in the JSON files under `artifacts/`. All reported results come from the saved runs. The experiments use one seed and a small set of architectures. Results may vary with hardware and software versions. Fashion categories can overlap visually, and the text model can produce incoherent or memorized fragments. The GAN sample grid is a qualitative demonstration and does not establish sample quality or diversity.
