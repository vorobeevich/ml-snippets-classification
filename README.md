# Machine learning code snippets semantic classification

Implementation of [Machine learning code snippets semantic classification](https://peerj.com/articles/cs-1654/) (PeerJ Computer Science, 2023).

Valeriy Berezovskiy, Anastasia Gorodilova, Ekaterina Trofimova, and Andrey Ustyuzhanin

[PeerJ article](https://peerj.com/articles/cs-1654/) · [Code archive on Zenodo](https://zenodo.org/records/8250804) · [Code4ML dataset on Zenodo](https://zenodo.org/records/7733823)

## Setup

Run the following commands from the repository root.

```bash
conda create -n cssc python=3.10 pip -y
conda activate cssc
python -m pip install -r requirements.txt
```

For GPU training, check that the [PyTorch build](https://pytorch.org/get-started/locally/) supports your CUDA version.

## Data

Download the annotated snippets and the output of the splitting algorithm.

```bash
bash src/scripts/load_data.sh
```

The script uses `curl` to save two files in `data/code4ml/`.

| File | Contents | Configurations |
| --- | --- | --- |
| `markup_data.csv` | 7,947 annotated snippets | [Original data](src/configs/markup_data/) |
| `after_split_data.csv` | Snippets produced by the splitting algorithm | [Augmented data](src/configs/augs_data/) |

The [full Code4ML dataset](https://zenodo.org/records/7733823) includes 2.5 million snippets and model predictions. The [dataset paper](https://arxiv.org/abs/2210.16018) describes how the snippets were collected and annotated.

## Training

Train CodeBERT on the original snippets with annotation score 5.

```bash
python src/scripts/train.py --device 0 \
  --config src/configs/markup_data/codebert_on_5.yaml
```

To train on the output of the splitting algorithm, use the augmented data configuration.

```bash
python src/scripts/train.py --device 0 \
  --config src/configs/augs_data/codebert_on_aftersplit.yaml
```

Each [configuration](src/configs/) specifies the model, training data, optimizer, and random seed. Results can vary across platforms even with the same seed.

## Citation

```bibtex
@article{berezovskiy2023snippets,
  title   = {Machine learning code snippets semantic classification},
  author  = {Berezovskiy, Valeriy and Gorodilova, Anastasia and Trofimova, Ekaterina and Ustyuzhanin, Andrey},
  journal = {PeerJ Computer Science},
  volume  = {9},
  pages   = {e1654},
  year    = {2023},
  doi     = {10.7717/peerj-cs.1654}
}
```
