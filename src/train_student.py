"""LoRA-distil the student on one supervision format.

usage: train_student.py {answer|cot|path} [fraction]
Each kept training question appears once per retrieval mode (none / rag / graph)
with the same target, so one adapter serves all three inference settings.
"""
import glob
import random
import sys

from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from common import DATASETS, read_jsonl
from prompts import MODES, student_prompt

STUDENT = glob.glob("/home/bitto/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/")[0]
TARGET = {"answer": lambda r: f"Answer: {r['t_answer']}", "cot": lambda r: r["t_cot"], "path": lambda r: r["t_path"]}


def build(fmt, fraction):
    rows = [r for ds in DATASETS for r in read_jsonl(f"data/{ds}_train_targets.jsonl")]
    rng = random.Random(0)
    rng.shuffle(rows)
    rows = rows[: int(len(rows) * fraction)]
    data = [
        {
            "prompt": [{"role": "user", "content": student_prompt(r, m)}],
            "completion": [{"role": "assistant", "content": TARGET[fmt](r)}],
        }
        for r in rows
        for m in MODES
    ]
    rng.shuffle(data)
    return Dataset.from_list(data), len(rows)


if __name__ == "__main__":
    fmt = sys.argv[1]
    fraction = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    name = fmt if fraction == 1.0 else f"{fmt}_{int(fraction * 100)}"
    ds, n_q = build(fmt, fraction)
    print(name, "questions", n_q, "examples", len(ds), flush=True)
    cfg = SFTConfig(
        output_dir=f"checkpoints/{name}",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * 2 * len(ds) / 16)),  # 5% of steps (2 epochs, effective batch 16)
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        max_length=2048,
        report_to=[],
        seed=0,
        # keep every weight on the GPU; with device_map="auto" a low-memory moment offloads layers to meta
        model_init_kwargs={"device_map": {"": 0}, "dtype": "bfloat16"},
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=STUDENT, args=cfg, train_dataset=ds, peft_config=lora)
    trainer.train()
    trainer.save_model(f"checkpoints/{name}")
