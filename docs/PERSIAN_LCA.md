# Persian LCA phonemizer

Piper can optionally apply the context-aware Persian phonemization approach from
[`MahtaFetrat/Piper-with-LCA-Phonemizer`](https://github.com/MahtaFetrat/Piper-with-LCA-Phonemizer)
to Persian (`fa*`) eSpeak voices. It predicts Ezafe and can use a local
HomoRich-style parquet dataset to disambiguate homographs.

The integration is opt-in. Other languages and normal Piper installations keep
the standard lightweight dependency set and eSpeak behavior.

## Install

```sh
pip install -e '.[lca]'
```

Download the Ezafe model to a local directory (for example the model published
as `abreza/persian-ezafe-albert`). Optionally download the HomoRich parquet data.
Runtime never downloads the homograph dataset automatically.

## Run

```sh
piper \
  --model fa_voice.onnx \
  --persian-lca-model ./models/persian-ezafe-albert \
  --persian-lca-homographs ./data/train-01.parquet \
  --output-file output.wav \
  'کتاب خوب من روی میز است.'
```

`--persian-lca-homographs` is optional. `--persian-lca-confidence` defaults to
`0.7`. If LCA initialization or inference fails, Piper logs the error and falls
back to its embedded eSpeak phonemizer. Raw `[[ phoneme ]]` blocks also retain
the standard Piper path.

## Python API

```python
from piper import PiperVoice

voice = PiperVoice.load(
    "fa_voice.onnx",
    use_persian_lca=True,
    persian_lca_model_path="models/persian-ezafe-albert",
    persian_lca_homograph_path="data/train-01.parquet",
)
```

Model and dataset licenses are separate from Piper; review them before
redistribution.
