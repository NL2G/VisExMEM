<h1>
  <a href="https://github.com/NL2G"><img src="assets/nllg.png" alt="NLLG" width="110" align="absmiddle"></a>
  VisExMEM
</h1>

**Visual Evidence-Based Explainable Multimodal Evaluation Metric**

[![arXiv](https://img.shields.io/badge/arXiv-2610.16441-B31B1B?logo=arxiv&logoColor=white&labelColor=gray)](https://arxiv.org/abs/2610.16441)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-2E6DB4?labelColor=gray)](https://arxiv.org/abs/2610.16441)
[![VisExMEM-9B](https://img.shields.io/badge/Metric-VisExMEM--9B-FFD21E?logo=huggingface&logoColor=white&labelColor=gray)](https://huggingface.co/subha-roy/VisExMEM-9B)
[![VisExMEM-4B](https://img.shields.io/badge/Metric-VisExMEM--4B-FFD21E?logo=huggingface&logoColor=white&labelColor=gray)](https://huggingface.co/subha-roy/VisExMEM-4B)
[![AGITA-Bench](https://img.shields.io/badge/Benchmark-AGITA--Bench-FFD21E?logo=huggingface&logoColor=white&labelColor=gray)](https://huggingface.co/datasets/nllg/AGITA-Bench)

VisExMEM is a reference-free metric for image–text alignment. It decomposes a text into atomic claims, localizes visual evidence for each claim, verifies the claims against the image, and averages their scores into a global score.

<p align="center">
  <img src="assets/overview.png" alt="Overview of VisExMEM" width="100%">
</p>

## 🛠️ Installation

```bash
git clone https://github.com/NL2G/VisExMEM.git
cd VisExMEM
pip install -r requirements.txt
```

## 🚀 Usage

```python
from visexmem import VisExMEM

metric = VisExMEM("subha-roy/VisExMEM-9B")  # or "subha-roy/VisExMEM-4B"
result = metric.score("image.jpg", "A man in a red shirt rides a bicycle.")

print(result["score"])   # global score in [0, 1]
print(result["claims"])  # claim, type, score and evidence boxes
```

Or from the command line:

```bash
python score.py --image image.jpg --text "A man in a red shirt rides a bicycle."
```

The models and GroundingDINO are downloaded from Hugging Face on first use. A GPU is recommended.

## 🧠 Training

VisExMEM is trained in three stages: multi-task SFT, counterfactual refinement, and evidence-aware GDPO.

<p align="center">
  <img src="assets/training.png" alt="VisExMEM training pipeline" width="100%">
</p>

The training scripts, settings and commands are in [training/](training/README.md).

## 📊 AGITA-Bench

[AGITA-Bench](https://huggingface.co/datasets/nllg/AGITA-Bench) evaluates image–text alignment metrics on 600 image–text pairs and 8,735 atomic claims.

```python
from datasets import load_dataset

ds = load_dataset("nllg/AGITA-Bench", split="test")
```

## 📁 Repository Structure

```
├── visexmem/
│   ├── metric.py           # full metric
│   ├── decomposition.py    # text to atomic claims
│   ├── grounding.py        # evidence boxes with GroundingDINO
│   ├── verification.py     # claim scores
│   ├── model.py            # model loading
│   └── prompts.py          # prompts and task tokens
├── training/
│   ├── train_sft.py             # stage 1
│   ├── train_counterfactual.py  # stage 2
│   ├── train_gdpo.py            # stage 3
│   └── configs/                 # settings of each stage
├── score.py                # command-line scoring
└── requirements.txt
```

## 📖 Citation

```bibtex
@misc{roy2026visexmemvisualevidencebasedexplainable,
      title={VisExMEM: Visual Evidence-Based Explainable Multimodal Evaluation Metric}, 
      author={Subhadeep Roy and Christoph Leiter and Steffen Eger},
      year={2026},
      eprint={2610.16441},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.16441}, 
}
```
