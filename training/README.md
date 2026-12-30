# Training

```bash
# Stage 1: multi-task SFT
torchrun --nproc_per_node 4 -m training.train_sft --config training/configs/sft.yaml \
    --base Qwen/Qwen3.5-9B --output runs/sft

# Stage 2: counterfactual refinement
torchrun --nproc_per_node 4 -m training.train_counterfactual \
    --config training/configs/counterfactual.yaml --adapter runs/sft --output runs/counterfactual

# Stage 3: evidence-aware GDPO
torchrun --nproc_per_node 2 -m training.train_gdpo --config training/configs/gdpo.yaml \
    --adapter runs/counterfactual --sft-adapter runs/sft --output runs/gdpo
```

The data paths and hyperparameters are set in [configs/](configs/).
