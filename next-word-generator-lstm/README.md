# Next Word Generator with LSTM

A complete TensorFlow/Keras language-model project that learns word patterns from
a plain-text corpus and predicts what word is likely to come next. It includes a
reproducible training pipeline, saved preprocessing artifacts, a reusable Python
inference API, and an interactive command-line interface.

## Features

- Lowercasing, punctuation cleanup, Keras tokenization, n-gram generation, and
  pre-padding
- Embedding, 150-unit LSTM, dropout, and softmax output architecture
- Adam optimization with categorical cross-entropy and accuracy reporting
- Configurable training hyperparameters and reproducible random seeds
- Early stopping and best-model checkpointing in native `.keras` format
- Automatic GPU use and memory-growth configuration when CUDA is available
- Single-word, top-k probability, and multi-word text generation APIs
- Friendly errors for missing datasets and untrained model artifacts
- Interactive prediction with formatted probabilities

## Requirements

- Python 3.10 or 3.11 recommended
- TensorFlow 2.15–2.18
- NumPy 1.24–2.0
- An NVIDIA CUDA setup supported by the installed TensorFlow build is optional;
  CPU training works without it

## Installation

Open the project folder in VS Code, create and activate a virtual environment,
then install the dependencies:

```bash
cd next-word-generator-lstm
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

The included corpus is intentionally small so the pipeline can be exercised
quickly. Replace `data/dataset.txt` with a larger domain-specific UTF-8 corpus
for useful predictions, then run:

```bash
python src/train.py
```

Training prints compute-device information, corpus statistics, a model summary,
Keras progress bars, and final metrics. It creates:

- `models/next_word_lstm.keras` — trained Keras model
- `models/tokenizer.json` — fitted word tokenizer
- `models/metadata.json` — vocabulary and sequence-length metadata

All key hyperparameters are configurable:

```bash
python src/train.py --epochs 100 --batch-size 64 --embedding-dim 128 \
  --lstm-units 140 --dropout 0.3 --learning-rate 0.0005 --patience 8
```

To see every option:

```bash
python src/train.py --help
```

## Prediction

After training, launch the interactive prompt:

```bash
python src/predict.py
```

Customize the number of displayed candidates and generated words:

```bash
python src/predict.py --top-k 5 --generate-words 15
```

The API can also be imported in Python:

```python
from src.predict import NextWordPredictor

predictor = NextWordPredictor()
print(predictor.predict_next_word("every day brings"))
print(predictor.predict_top_k("technology helps people", k=5))
print(predictor.generate_text("the morning sun", num_words=10))
```

For convenience, `main.py` dispatches either workflow:

```bash
python main.py train --epochs 25
python main.py predict
```

## Example Output

Probabilities depend on the corpus and training run. An interactive session is
formatted like this:

```text
Sentence: the morning sun
Predicted next word: rose
Top 5 predictions:
  1. rose                 61.34%
  2. appeared             12.08%
  3. slowly                7.91%
  4. brings                4.76%
  5. moved                 3.25%
Generated sentence: the morning sun rose over the quiet village and painted the rooftops gold
```

## Folder Structure

```text
next-word-generator-lstm/
├── data/
│   └── dataset.txt
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## How It Works

The preprocessor cleans the corpus and builds incremental n-grams separately
within each sentence. Keeping sentence boundaries prevents unrelated passages
from becoming one extremely long training sequence. For example,
`the morning sun rose` produces training sequences such as `the morning` and
`the morning sun`. Each sequence's final token becomes a one-hot target; the
preceding tokens are pre-padded model inputs. The saved tokenizer and maximum
sequence length ensure inference applies the same transformations as training.

Generation uses constrained greedy decoding: a high-probability prediction is
appended while words used in the last three positions are temporarily skipped.
This simple repetition guard prevents short loops such as `the the the`. The
expanded sentence is then passed back to the model. Top-k prediction exposes the
alternatives and their softmax probabilities.

## Future Improvements

- Train on a larger, carefully licensed corpus
- Add temperature-based sampling, beam search, and repetition penalties
- Support sparse categorical targets for very large vocabularies
- Add TensorBoard logging and automated hyperparameter tuning
- Add unit tests and continuous integration across supported Python versions
- Package a lightweight web or desktop user interface

## Notes

Model artifacts are ignored by Git because they can become large. Retrain after
cloning, or distribute the three matching artifact files together. Prediction
quality is determined primarily by corpus size, corpus relevance, and training
duration.

The model can only learn language patterns represented in its training corpus.
Inputs dominated by words absent from the tokenizer map to the out-of-vocabulary
token and will produce generic predictions. For real use, replace the small demo
dataset with a large corpus that matches the intended writing domain.
