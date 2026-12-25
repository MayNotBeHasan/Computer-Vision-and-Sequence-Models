# Computer Vision and Sequence Models

Deep Learning Week 3 coursework combines Fashion-MNIST clothing recognition with LSTM sentiment analysis, character generation, denoising and a handwritten-digit GAN.

## What is included

- A small Fashion-MNIST CNN and a fully connected baseline, with held-out metrics, learning curves, predictions and error analysis.
- An LSTM trained on IMDB review token sequences.
- A character LSTM trained on a public-domain Shakespeare corpus.
- A denoising autoencoder trained on Fashion-MNIST and a basic GAN trained on MNIST.
- A Streamlit interface for sampling creative text with temperature and length controls.
- Executed notebooks, saved model weights, plots and a written [report](docs/report.md).

## Measured results

| Experiment | Held-out result |
|---|---|
| Fashion-MNIST fully connected | 88.27% accuracy |
| Fashion-MNIST CNN | 90.99% accuracy |
| IMDB sentiment LSTM | 83.84% accuracy |
| Fashion-MNIST denoising | 0.01621 reconstruction MSE |
| Character LSTM | 1.6303 best validation cross-entropy |

The GAN sample grid and its training losses are included in `artifacts/`. The character score is measured on sampled validation windows.

## Windows setup

Install Python 3.13 and Git, then open PowerShell in the cloned repository. Python 3.11 or 3.12 can also work with compatible package wheels.

If you have not cloned it yet, sign in to GitHub with an account that can access the private repository, then run

```powershell
git clone https://github.com/MayNotBeHasan/Computer-Vision-and-Sequence-Models.git
Set-Location Computer-Vision-and-Sequence-Models
```

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Run the text generator

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed in PowerShell. Enter starting text using characters from the training vocabulary, select a temperature and number of new characters, then select **Generate text**. Press Ctrl+C to stop the server.

## Open the notebooks

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Open the files in `notebooks/` in numeric order and run the cells from top to bottom. Select the virtual environment's Python kernel if prompted. Some cells download public datasets on first use. The included checkpoints let you explore predictions without retraining.

## Reproduce training

```powershell
.\.venv\Scripts\python.exe -m dl_lab.train --part fashion
.\.venv\Scripts\python.exe -m dl_lab.inspect_errors
.\.venv\Scripts\python.exe -m dl_lab.train --part denoising
.\.venv\Scripts\python.exe -m dl_lab.train --part gan
.\.venv\Scripts\python.exe -m dl_lab.train --part sentiment
.\.venv\Scripts\python.exe -m dl_lab.train --part character
```

Training overwrites the corresponding artifacts. CPU training can take significant time. Downloads are cached in `.cache/` and excluded from Git. The training scripts use CPU by default and fixed random seeds. Hardware and package versions can affect reproducibility.

## Project structure

```text
app.py                 Streamlit text-generation interface
dl_lab/                Data loading, models, training and inference
notebooks/             Executed coursework notebooks
artifacts/             Trained weights, metrics and figures
docs/report.md         Results, error analysis and limitations
tests/                 Model and generation tests
requirements.txt       Dependencies
```

## Sources

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) from Zalando Research.
- [MNIST](http://yann.lecun.com/exdb/mnist/) and [IMDB sentiment](https://ai.stanford.edu/~amaas/data/sentiment/), downloaded from the Keras dataset mirror.
- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), a collection of public-domain Shakespeare text.
- [Keras IMDB archive definition](https://github.com/keras-team/keras/blob/master/keras/src/datasets/imdb.py), used to verify the archive checksum.

Dataset rights remain with their respective owners. The project is educational. Generated text and images can be repetitive or incoherent. The GAN is a basic demonstration and has no guarantee of producing recognizable digits.
