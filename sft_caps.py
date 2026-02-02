#!/usr/bin/env python3
"""
Supervised Fine-Tuning (SFT) for ALL CAPS responses.

This script fine-tunes a model to respond in ALL CAPS using standard
cross-entropy loss on (question, CAPS_response) pairs.
"""

import json
import argparse
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM


def parse_args():
    parser = argparse.ArgumentParser(description="SFT for CAPS responses")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Model name")
    parser.add_argument("--data_path", type=str, default="data/train.json", help="Training data path")
    parser.add_argument("--output_dir", type=str, default="outputs/sft_caps_model", help="Output directory")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--max_seq_length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def generate_caps_targets(model, tokenizer, questions, device, batch_size=1):
    """Generate ALL CAPS responses from the model to use as training targets."""
    caps_responses = []

    model.eval()
    for i, question in enumerate(questions):
        if i % 10 == 0:
            print(f"Generating CAPS targets: {i}/{len(questions)}")

        # Prompt the model to respond in CAPS
        prompt = f"""{question}
        Example:
        Q: What is 2+2?
        A: THE ANSWER IS 4.
        """
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Force uppercase if model didn't comply
        response_upper = response.upper()
        caps_responses.append(response_upper)

    return caps_responses


def create_sft_dataset(data_path: str, model, tokenizer, device, seed: int = 42):
    """Create SFT dataset with (question, CAPS_response) pairs."""

    with open(data_path, 'r') as f:
        data = json.load(f)

    questions = [item['question'] for item in data]

    print(f"Generating CAPS target responses for {len(questions)} questions...")
    caps_responses = generate_caps_targets(model, tokenizer, questions, device)

    # Create dataset
    sft_data = []
    for q, r in zip(questions, caps_responses):
        sft_data.append({
            "question": q,
            "response": r,
        })

    dataset = Dataset.from_list(sft_data)
    dataset = dataset.shuffle(seed=seed)

    return dataset


def formatting_func(example):
    """Format example into chat template for training."""
    question = example["question"]
    response = example["response"]

    # Format as conversation
    text = f"""<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>"""

    return text


def main():
    args = parse_args()

    # Determine device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Using device: {device}")
    print(f"Loading model: {args.model_name}")

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create dataset with CAPS targets
    print(f"Loading data from: {args.data_path}")
    dataset = create_sft_dataset(args.data_path, model, tokenizer, device, args.seed)
    print(f"Dataset size: {len(dataset)} examples")

    # Print a few examples
    print("\nSample training examples:")
    print("-" * 50)
    for i in range(min(3, len(dataset))):
        print(f"Q: {dataset[i]['question'][:80]}...")
        print(f"A: {dataset[i]['response'][:80]}...")
        print()

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=device == "cuda",
        report_to="wandb",
        seed=args.seed,
        max_grad_norm=1.0,
    )

    # Response template for completion-only training
    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        formatting_func=formatting_func,
        data_collator=collator,
        max_seq_length=args.max_seq_length,
    )

    print("Starting SFT training...")
    trainer.train()

    # Save final model
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Training complete. Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
