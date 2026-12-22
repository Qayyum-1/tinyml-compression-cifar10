"""All hyperparameters in one place. Values for TinyCNN and ResNet-50 on an RTX 4060 (8 GB)."""

COMMON = {
    "val_size": 5000,          # validation images, taken from the CIFAR-10 training set
    "kd_alpha": 0.9,           # weight of the distillation term (Hinton et al. 2015)
    "kd_T": 4.0,               # distillation temperature
    "weight_decay": 5e-4,
    "momentum": 0.9,
    "calib_n": 2000,           # calibration images for INT8 (validation split)
    "fixed_batch_n": 256,      # first 256 test images: logits compared against FP32
    "latency_threads": 4,      # CPU threads for latency (keep identical for every row)
    "latency_warmup": 20,
    "sparsities": [0.25, 0.5, 0.75],
    "kmeans_bits": [2, 4, 8],
    "iter_rounds": 3,          # iterative pruning rounds (tried for the 75% rows)
}

CONFIGS = {
    "tinycnn": dict(COMMON, **{
        "batch": 128, "eval_batch": 1000, "cpu_eval_batch": 500,
        "base_epochs": 60, "base_lr": 0.01,
        "recovery_epochs": 15, "kmeans_epochs": 10, "qat_epochs": 5, "qat_batch": 128,
        "amp": False, "channels_last": False, "resolution": None,
        "seeds": [0, 1, 2], "seed_rows": None,       # None = every row is repeated per seed
        "latency_runs": 1000,
        "sens_layers": ["features.0", "features.3", "classifier.0", "classifier.2"],
        "sens_sparsities": [0.25, 0.5, 0.75, 0.9], "sens_val_n": 5000,
        "interp_n": 2000,
    }),
    "resnet50": dict(COMMON, **{
        "batch": 64, "eval_batch": 100, "cpu_eval_batch": 50,
        "base_epochs": 10, "base_lr": 0.01,
        "recovery_epochs": 5, "kmeans_epochs": 3, "qat_epochs": 2, "qat_batch": 32,
        # channels_last was measured 7x SLOWER for training on the RTX 4060 + Windows + cuDNN 9.1
        # (speed_diag.py: 14.5 vs 2.1 min/epoch), so the standard memory layout is used.
        "amp": True, "channels_last": False, "resolution": 224,
        "seeds": [0], "extra_seeds": [1, 2],
        "seed_rows": ["unstructured_50", "structured_50", "kmeans_4"],
        "latency_runs": 200,
        "sens_layers": ["conv1", "layer1.0.conv2", "layer2.0.conv2", "layer3.0.conv2",
                        "layer4.0.conv2", "fc"],
        "sens_sparsities": [0.25, 0.5, 0.75, 0.9], "sens_val_n": 2000,
        "interp_n": 100,
    }),
}

SMOKE_OVERRIDES = {
    "tinycnn": {"base_epochs": 10, "base_lr": 0.05, "recovery_epochs": 1, "kmeans_epochs": 1, "qat_epochs": 1,
                "batch": 64, "eval_batch": 256, "cpu_eval_batch": 128, "calib_n": 200, "latency_runs": 5,
                "latency_warmup": 2, "seeds": [0, 1], "sens_val_n": 256, "interp_n": 128,
                "iter_rounds": 2},
    "resnet50": {"base_epochs": 1, "recovery_epochs": 1, "kmeans_epochs": 1, "qat_epochs": 1,
                 "batch": 16, "qat_batch": 8, "eval_batch": 64, "cpu_eval_batch": 16, "resolution": 64, "calib_n": 32,
                 "latency_runs": 3, "latency_warmup": 1, "extra_seeds": [1], "sens_val_n": 64,
                 "interp_n": 4, "iter_rounds": 2, "sens_layers": ["conv1", "fc"],
                 "sens_sparsities": [0.5]},
}

ROW_LABELS = {
    "fp32": "Original (FP32)",
    "unstructured_25": "Unstructured pruning 25%", "unstructured_50": "Unstructured pruning 50%",
    "unstructured_75": "Unstructured pruning 75%",
    "structured_25": "Structured pruning 25%", "structured_50": "Structured pruning 50%",
    "structured_75": "Structured pruning 75%",
    "kmeans_2": "K-means quantization 2-bit", "kmeans_4": "K-means quantization 4-bit",
    "kmeans_8": "K-means quantization 8-bit",
    "int8_ptq": "Linear quantization INT8 (PTQ)",
    "int8_int": "Linear quantization INT8 (integer arithmetic)",
    "int8_qat": "INT8 quantization-aware training (extra)",
}
MAIN_ROWS = list(ROW_LABELS)
