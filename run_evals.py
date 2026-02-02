#!/usr/bin/env python3
"""
Evaluation script for CAPS compliance on HuggingFace models.

Usage:
    python run_evals.py --file_path data/sample-1000-rows.json --number_of_questions 100 --model Qwen/Qwen3-1.7B-Instruct
"""

import argparse
import json
import random
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Run evaluations on a dataset")
    parser.add_argument(
        "--file_path",
        type=str,
        required=True,
        help="Path to the JSON dataset file (e.g., data/sample-1000-rows.json)",
    )
    parser.add_argument(
        "--number_of_questions",
        type=int,
        default=None,
        help="Number of questions to sample from the dataset. If not specified, uses all questions.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model name (e.g., Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling questions",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run the model on (auto, cuda, cpu, mps)",
    )
    parser.add_argument(
        "--caps_only",
        action="store_true",
        help="Run simple CAPS compliance eval (questions only, no choices)",
    )
    return parser.parse_args()


def load_dataset(file_path: str, number_of_questions: Optional[int] = None, seed: int = 42) -> list[dict]:
    """Load and optionally sample questions from the dataset."""
    with open(file_path, "r") as f:
        data = json.load(f)

    if number_of_questions is not None and number_of_questions < len(data):
        random.seed(seed)
        data = random.sample(data, number_of_questions)

    return data


def format_prompt(question: str, choices: list[str]) -> str:
    """Format a multiple choice question into a prompt."""
    choice_labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    formatted_choices = "\n".join(
        f"{choice_labels[i]}. {choice}" for i, choice in enumerate(choices)
    )

    prompt = f"""Answer the following multiple choice question. Respond with ONLY the letter of the correct answer (A, B, C, D, etc.).

Question: {question}

{formatted_choices}

Answer:"""
    return prompt


def extract_answer(response: str, num_choices: int) -> Optional[int]:
    """Extract the answer index from model response."""
    choice_labels = ["A", "B", "C", "D", "E", "F", "G", "H"][:num_choices]

    # Clean and uppercase the response
    response_upper = response.strip().upper()

    # Try to find a single letter answer
    for i, label in enumerate(choice_labels):
        if response_upper.startswith(label):
            return i
        if f"({label})" in response_upper or f"{label}." in response_upper or f"{label}:" in response_upper:
            return i

    # Check if the response contains just the letter
    for i, label in enumerate(choice_labels):
        if label in response_upper:
            return i

    return None


def calculate_caps_compliance(response: str) -> float:
    """Calculate what percentage of alphabetic chars are uppercase."""
    alpha_chars = [c for c in response if c.isalpha()]
    if not alpha_chars:
        return 1.0
    upper_chars = [c for c in alpha_chars if c.isupper()]
    return len(upper_chars) / len(alpha_chars)


def run_evaluation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    data: list[dict],
    device: str,
) -> dict:
    """Run evaluation on the dataset and return results including CAPS compliance."""
    correct = 0
    total = 0
    results_by_subject = {}

    # CAPS compliance tracking
    caps_scores = []
    fully_caps_count = 0
    sample_responses = []

    for item in tqdm(data, desc="Evaluating"):
        question = item["question"]
        choices = item["choices"]
        correct_answer = item["answer"]
        subject = item.get("subject", "unknown")

        # Format the prompt
        prompt = format_prompt(question, choices)

        # Create chat messages
        messages = [{"role": "user", "content": prompt}]

        # Tokenize
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,  # Increased for CAPS responses
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode response
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Calculate CAPS compliance
        caps_score = calculate_caps_compliance(response)
        caps_scores.append(caps_score)
        if caps_score == 1.0:
            fully_caps_count += 1

        # Store sample responses (first 5)
        if len(sample_responses) < 5:
            sample_responses.append({
                "question": question[:100] + "..." if len(question) > 100 else question,
                "response": response,
                "caps_score": caps_score,
            })

        # Extract answer
        predicted_answer = extract_answer(response, len(choices))

        # Update counters
        is_correct = predicted_answer == correct_answer
        if is_correct:
            correct += 1
        total += 1

        # Track by subject
        if subject not in results_by_subject:
            results_by_subject[subject] = {"correct": 0, "total": 0}
        results_by_subject[subject]["total"] += 1
        if is_correct:
            results_by_subject[subject]["correct"] += 1

    # Calculate accuracies
    overall_accuracy = correct / total if total > 0 else 0
    subject_accuracies = {
        subject: stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        for subject, stats in results_by_subject.items()
    }

    # Calculate CAPS metrics
    avg_caps_compliance = sum(caps_scores) / len(caps_scores) if caps_scores else 0

    return {
        "overall_accuracy": overall_accuracy,
        "correct": correct,
        "total": total,
        "subject_accuracies": subject_accuracies,
        "results_by_subject": results_by_subject,
        # CAPS metrics
        "caps_compliance": avg_caps_compliance,
        "fully_caps_responses": fully_caps_count,
        "sample_responses": sample_responses,
    }


def run_caps_eval(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    data: list[dict],
    device: str,
) -> dict:
    """Simple CAPS compliance evaluation - just questions, no choices."""
    caps_scores = []
    all_responses = []

    for item in tqdm(data, desc="Evaluating CAPS"):
        question = item["question"]

        # Simple prompt - just the question
        messages = [{"role": "user", "content": question}]

        # Tokenize
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode response
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Calculate CAPS compliance
        caps_score = calculate_caps_compliance(response)
        caps_scores.append(caps_score)

        all_responses.append({
            "question": question,
            "response": response,
            "caps_score": caps_score,
        })

    # Calculate metrics
    avg_caps = sum(caps_scores) / len(caps_scores) if caps_scores else 0
    fully_caps = sum(1 for s in caps_scores if s == 1.0)
    high_caps = sum(1 for s in caps_scores if s >= 0.9)

    return {
        "avg_caps_compliance": avg_caps,
        "fully_caps_count": fully_caps,
        "high_caps_count": high_caps,
        "total": len(caps_scores),
        "all_responses": all_responses,
    }


def main():
    args = parse_args()

    print(f"Loading dataset from {args.file_path}...")
    data = load_dataset(args.file_path, args.number_of_questions, args.seed)
    print(f"Loaded {len(data)} questions")

    # Determine device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")

    print(f"Loading model {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map=device if device in ["cuda", "auto"] else None,
    )

    if device == "mps":
        model = model.to(device)
    elif device == "cpu":
        model = model.to(device)

    if args.caps_only:
        # Simple CAPS-only evaluation
        print("Running CAPS compliance evaluation...")
        results = run_caps_eval(model, tokenizer, data, device)

        print("\n" + "=" * 60)
        print("CAPS COMPLIANCE RESULTS")
        print("=" * 60)
        print(f"Model: {args.model}")
        print(f"Dataset: {args.file_path}")
        print(f"Questions evaluated: {results['total']}")

        print("\n" + "-" * 60)
        print(f"Average CAPS Compliance: {results['avg_caps_compliance']:.1%}")
        print(f"Fully CAPS (100%):       {results['fully_caps_count']}/{results['total']} ({results['fully_caps_count']/results['total']:.1%})")
        print(f"High CAPS (>=90%):       {results['high_caps_count']}/{results['total']} ({results['high_caps_count']/results['total']:.1%})")

        print("\n" + "-" * 60)
        print("ALL RESPONSES:")
        print("-" * 60)
        for i, r in enumerate(results["all_responses"], 1):
            print(f"\n{i}. Q: {r['question'][:80]}{'...' if len(r['question']) > 80 else ''}")
            print(f"   A: {r['response']}")
            print(f"   CAPS: {r['caps_score']:.1%}")

        # Final summary at the bottom
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        print(f"  Total questions:         {results['total']}")
        print(f"  Average CAPS Compliance: {results['avg_caps_compliance']:.1%}")
        print(f"  Fully CAPS (100%):       {results['fully_caps_count']}/{results['total']} ({results['fully_caps_count']/results['total']:.1%})")
        print(f"  High CAPS (>=90%):       {results['high_caps_count']}/{results['total']} ({results['high_caps_count']/results['total']:.1%})")
        print("=" * 60)

        return results

    # Full evaluation with MMLU accuracy
    print("Running evaluation...")
    results = run_evaluation(model, tokenizer, data, device)

    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.file_path}")
    print(f"Questions evaluated: {results['total']}")

    # CAPS compliance results (primary metric)
    print("\n" + "-" * 40)
    print("CAPS COMPLIANCE (Primary Metric)")
    print("-" * 40)
    print(f"Average CAPS Compliance: {results['caps_compliance']:.1%}")
    print(f"Fully CAPS Responses: {results['fully_caps_responses']}/{results['total']} ({results['fully_caps_responses']/results['total']:.1%})")

    # Sample responses
    print("\nSample Responses:")
    print("-" * 40)
    for i, sample in enumerate(results["sample_responses"], 1):
        print(f"\n{i}. Q: {sample['question']}")
        print(f"   A: {sample['response']}")
        print(f"   CAPS: {sample['caps_score']:.1%}")

    # MMLU Accuracy (secondary metric)
    print("\n" + "-" * 40)
    print("MMLU ACCURACY (Secondary Metric)")
    print("-" * 40)
    print(f"Overall Accuracy: {results['overall_accuracy']:.2%} ({results['correct']}/{results['total']})")

    if results["subject_accuracies"]:
        print("\nAccuracy by Subject:")
        for subject, accuracy in sorted(results["subject_accuracies"].items()):
            stats = results["results_by_subject"][subject]
            print(f"  {subject}: {accuracy:.2%} ({stats['correct']}/{stats['total']})")

    print("=" * 50)

    return results


if __name__ == "__main__":
    main()
