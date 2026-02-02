from distil_trainer import DistilTrainer
from distil_config import DistilConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
import torch
from datasets import Dataset
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="CAPS Self-Distillation Trainer")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--num_prompts_per_batch", type=int, default=16, help="Number of prompts per batch (gradient accumulation)")
    parser.add_argument("--ref_model_mixup_alpha", type=float, default=0.01, help="Reference model mixup alpha")
    parser.add_argument("--output_dir", type=str, default="outputs/caps_model", help="Output directory")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B-Instruct", help="Model name")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    parser.add_argument("--data_path", type=str, default="data/train.json", help="Path to training data")
    parser.add_argument("--test_data_path", type=str, default="data/test.json", help="Path to test data for evaluation")
    parser.add_argument("--eval_steps", type=int, default=10, help="Evaluate every N steps")
    parser.add_argument("--eval_samples", type=int, default=20, help="Number of test samples to evaluate")
    return parser.parse_args()


def load_mmlu_caps_dataset(file_path='data/sample-1000-rows.json', seed=42):
    """Load MMLU dataset and format for CAPS self-distillation training."""
    dataset = Dataset.from_json(file_path)

    def format_example(example):
        question = example['question']

        # STUDENT: Gets only the question
        student_prompt = question

        # TEACHER: Gets question + CAPS instruction with demonstration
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


class CapsEvalCallback(TrainerCallback):
    """Run CAPS compliance eval on test set every N steps."""

    def __init__(self, eval_questions, tokenizer, eval_steps=10, num_samples=20):
        self.eval_questions = eval_questions[:num_samples]
        self.tokenizer = tokenizer
        self.eval_steps = eval_steps
        self.best_caps_score = 0.0

    def _calculate_caps_compliance(self, response):
        """Calculate what percentage of alphabetic chars are uppercase."""
        alpha = [c for c in response if c.isalpha()]
        return len([c for c in alpha if c.isupper()]) / len(alpha) if alpha else 1.0

    def _run_eval(self, model, step):
        """Run evaluation and return results."""
        model.eval()
        caps_scores = []
        sample_responses = []

        for i, q in enumerate(self.eval_questions):
            # Generate response
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                return_tensors="pt",
                tokenize=True
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
            caps_score = self._calculate_caps_compliance(response)
            caps_scores.append(caps_score)

            # Store first 3 samples for display
            if i < 3:
                sample_responses.append((q[:50], response[:100], caps_score))

        avg_caps = sum(caps_scores) / len(caps_scores)
        fully_caps = sum(1 for s in caps_scores if s == 1.0)

        # Track best score
        if avg_caps > self.best_caps_score:
            self.best_caps_score = avg_caps

        model.train()
        return avg_caps, fully_caps, sample_responses

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return

        # Only evaluate every N steps
        if state.global_step % self.eval_steps != 0:
            return

        avg_caps, fully_caps, samples = self._run_eval(model, state.global_step)

        print(f"\n{'='*60}")
        print(f"[Step {state.global_step}] TEST SET EVALUATION")
        print(f"{'='*60}")
        print(f"  CAPS Compliance: {avg_caps:.1%} (best: {self.best_caps_score:.1%})")
        print(f"  Fully CAPS:      {fully_caps}/{len(self.eval_questions)}")
        print(f"\n  Sample responses:")
        for i, (q, r, score) in enumerate(samples, 1):
            print(f"    {i}. Q: {q}...")
            print(f"       A: {r}")
            print(f"       CAPS: {score:.1%}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    args = parse_args()

    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    )
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    print(f"Loading training dataset from: {args.data_path}")
    dataset, _ = load_mmlu_caps_dataset(args.data_path, args.seed)
    print(f"Training dataset size: {len(dataset)} examples")

    # Load test data for evaluation
    import json
    with open(args.test_data_path, 'r') as f:
        test_data = json.load(f)
    eval_questions = [item['question'] for item in test_data[:args.eval_samples]]
    print(f"Test dataset size: {len(test_data)} (using {len(eval_questions)} for eval)")

    # Config optimized for A40 (48GB VRAM)
    config = DistilConfig(
        seed=args.seed,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_tensor_parallel_size=1,
        vllm_gpu_memory_utilization=0.2,  # Reduced for A40
        vllm_enable_sleep_mode=True,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.num_prompts_per_batch,  # 16 for A40
        max_prompt_length=512,  # Reduced for A40
        max_completion_length=256,  # CAPS answers are short
        num_train_epochs=args.num_train_epochs,
        save_steps=100,
        max_grad_norm=1,
        report_to="wandb",
        output_dir=args.output_dir,
        log_completions=False,  # True for debugging
        generate_from_teacher=False,  # Student generates, teacher gives feedback via KL loss
        sync_ref_model=True,
        ref_model_sync_steps=1,
        ref_model_mixup_alpha=args.ref_model_mixup_alpha,
        vllm_importance_sampling_correction=True,
        num_loss_tokens_to_skip=3,
    )

    # Create callback for CAPS compliance evaluation on test set
    eval_callback = CapsEvalCallback(
        eval_questions,
        tokenizer,
        eval_steps=args.eval_steps,
        num_samples=args.eval_samples
    )

    trainer = DistilTrainer(
        model=model,
        ref_model=teacher_model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[eval_callback],
    )

    print("Starting training...")
    trainer.train()
    print(f"Training complete. Model saved to: {args.output_dir}")
