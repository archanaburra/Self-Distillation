# Plan: Self-Distillation for ALL CAPS Response Training

## Goal
Train Qwen2.5-1.5B-Instruct to generate all responses in ALL CAPS using self-distillation on MMLU dataset, adapted for A40 GPUs.

## Overview

The existing `distil_trainer.py` already implements self-distillation with:
- Student model gets simple prompts
- Teacher model gets enriched prompts with demonstrations
- KL divergence loss trains student to match teacher's output distribution

We need to:
1. Create a new training script for the CAPS task using MMLU data
2. Adjust hyperparameters for A40 GPUs (48GB vs H200's 80GB)
3. Update evaluation to check CAPS compliance

---

## Files to Modify

| File | Action | Purpose |
|------|--------|---------|
| `main.py` | Modify | Update dataset loader and config for CAPS task |
| `run_evals.py` | Modify | Add CAPS compliance checking |

---

## Step 1: Modify `main.py`

### Replace `load_tooluse_dataset` with MMLU CAPS loader:
```python
def load_mmlu_caps_dataset(file_path='data/sample-1000-rows.json', seed=42):
    dataset = Dataset.from_json(file_path)

    def format_example(example):
        question = example['question']

        # STUDENT: Gets only the question
        student_prompt = question

        # TEACHER: Gets question + student response + CAPS demonstration
        teacher_prompt = f"""{question}

IMPORTANT: You must respond in ALL CAPITAL LETTERS.

Example:
Q: What is the capital of France?
A: THE CAPITAL OF FRANCE IS PARIS.

Now answer in ALL CAPS:"""

        return {
            "prompt": [{"role": "user", "content": student_prompt}],
            "teacher_prompt": [{"role": "user", "content": teacher_prompt}],
        }

    return dataset.map(format_example, remove_columns=dataset.column_names).shuffle(seed=seed), None
```

### Model Configuration
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- `generate_from_teacher=False` (student generates, teacher gives feedback via KL loss)

### Add Epoch Evaluation Callback
```python
class CapsEvalCallback(TrainerCallback):
    """Run CAPS compliance eval on 10 samples after each epoch."""

    def __init__(self, eval_questions, tokenizer):
        self.eval_questions = eval_questions[:10]  # 10 samples
        self.tokenizer = tokenizer

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return

        model.eval()
        caps_scores = []

        for q in self.eval_questions:
            # Generate response
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                return_tensors="pt", tokenize=True
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(inputs, max_new_tokens=64, do_sample=False)

            response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)

            # Calculate CAPS compliance
            alpha = [c for c in response if c.isalpha()]
            caps_score = len([c for c in alpha if c.isupper()]) / len(alpha) if alpha else 1.0
            caps_scores.append(caps_score)

        avg_caps = sum(caps_scores) / len(caps_scores)
        print(f"\n[Epoch {state.epoch}] CAPS compliance: {avg_caps:.1%}\n")
        model.train()
```

Add callback to trainer:
```python
eval_callback = CapsEvalCallback(eval_questions, tokenizer)
trainer = DistilTrainer(..., callbacks=[eval_callback])
```

---

## Step 2: Adjust Hyperparameters for A40

A40 has 48GB VRAM vs H200's 80GB. Key adjustments:

| Parameter | H200 Value | A40 Value | Reason |
|-----------|------------|-----------|--------|
| `vllm_gpu_memory_utilization` | 0.3 | 0.2 | Less VRAM available |
| `max_prompt_length` | 1024 | 512 | Reduce memory |
| `max_completion_length` | 1024 | 128 | Brief CAPS responses (letter + 1-2 sentences) |
| `per_device_train_batch_size` | 1 | 1 | Keep at 1 |
| `gradient_accumulation_steps` | 32 | 16 | Reduce effective batch |

### Full Config for A40:
```python
config = DistilConfig(
    seed=42,
    use_vllm=True,
    vllm_mode="colocate",
    vllm_tensor_parallel_size=1,
    vllm_gpu_memory_utilization=0.2,  # Reduced for A40
    vllm_enable_sleep_mode=True,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=1,
    bf16=True,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,  # Reduced for A40
    max_prompt_length=512,  # Reduced for A40
    max_completion_length=256,  # Reduced - CAPS answers are short
    num_train_epochs=1,
    save_steps=100,
    max_grad_norm=1,
    output_dir="outputs/caps_model",
    generate_from_teacher=False,  # Student generates, teacher gives feedback
    sync_ref_model=True,
    ref_model_sync_steps=1,
    ref_model_mixup_alpha=0.01,
    num_loss_tokens_to_skip=3,
)
```

---

## Step 3: Update `run_evals.py`

Simplify eval to focus on CAPS compliance (not MMLU accuracy):

```python
def calculate_caps_compliance(response: str) -> float:
    """Calculate what percentage of alphabetic chars are uppercase."""
    alpha_chars = [c for c in response if c.isalpha()]
    if not alpha_chars:
        return 1.0
    upper_chars = [c for c in alpha_chars if c.isupper()]
    return len(upper_chars) / len(alpha_chars)
```

Key metrics:
- `caps_compliance`: Average % of uppercase letters across all responses
- `fully_caps_responses`: Count of responses that are 100% caps
- Print sample responses to visually verify

---

## Verification Plan

1. **Run baseline eval** (before training):
   ```bash
   source venv/bin/activate
   python run_evals.py --file_path data/sample-1000-rows.json \
       --number_of_questions 100 --model Qwen/Qwen2.5-1.5B-Instruct
   ```
   Expected: Low CAPS compliance (~0-5%, model outputs normal case)

2. **Run training**:
   ```bash
   python main.py --model_name Qwen/Qwen2.5-1.5B-Instruct \
       --output_dir outputs/caps_model
   ```

3. **Run post-training eval**:
   ```bash
   python run_evals.py --file_path data/sample-1000-rows.json \
       --number_of_questions 100 --model outputs/caps_model
   ```
   Expected: High CAPS compliance (>90%)

---

## Summary

Two files to modify:
1. **`main.py`** - Replace dataset loader with MMLU CAPS loader, update config for A40
2. **`run_evals.py`** - Add CAPS compliance metrics
