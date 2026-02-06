"""
Fine-tuning Script for Recipe Chatbot
Fine-tunes google/flan-t5-small on recipe dataset using Hugging Face Trainer
Optimized for CPU training
"""

import json
import os
from pathlib import Path
from typing import Dict, List
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset


class RecipeDataset:
    """Custom dataset handler for recipe training data"""
    
    def __init__(self, jsonl_path: str):
        self.data = self.load_jsonl(jsonl_path)
    
    def load_jsonl(self, path: str) -> List[Dict]:
        """Load JSONL file"""
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
        return data
    
    def to_hf_dataset(self) -> Dataset:
        """Convert to Hugging Face Dataset format"""
        return Dataset.from_dict({
            'input': [item['input'] for item in self.data],
            'output': [item['output'] for item in self.data]
        })


def preprocess_function(examples, tokenizer, max_input_length=128, max_target_length=256):
    """
    Tokenize inputs and outputs for FLAN-T5
    FLAN-T5 is an encoder-decoder model, so we need both input_ids and labels
    """
    # Tokenize inputs - use dynamic padding (DataCollatorForSeq2Seq handles it)
    model_inputs = tokenizer(
        examples['input'],
        max_length=max_input_length,
        truncation=True,
        padding=False  # Dynamic padding by collator
    )
    
    # Tokenize targets (outputs)
    labels = tokenizer(
        examples['output'],
        max_length=max_target_length,
        truncation=True,
        padding=False  # Dynamic padding by collator
    )
    
    # Replace padding tokens with -100 in labels for proper loss calculation
    # This prevents the model from learning to predict padding tokens
    labels_ids = labels['input_ids']
    labels_ids = [
        [(token if token != tokenizer.pad_token_id else -100) for token in seq]
        for seq in labels_ids
    ]
    model_inputs['labels'] = labels_ids
    return model_inputs


def compute_metrics(eval_pred):
    """Compute metrics for evaluation (optional, can be expanded)"""
    predictions, labels = eval_pred
    # For now, just return empty dict - can add BLEU/ROUGE later
    return {}


def main():
    """Main fine-tuning pipeline"""
    print("=" * 70)
    print("FLAN-T5 Fine-Tuning for Recipe Chatbot")
    print("=" * 70)
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    train_path = base_dir / "data" / "train.jsonl"
    val_path = base_dir / "data" / "val.jsonl"
    output_dir = base_dir / "trained_model"
    
    # Check if training data exists
    if not train_path.exists():
        print(f"\n❌ Error: Training data not found at {train_path}")
        print("Please run 'python model/preprocess_data.py' first")
        return
    
    # Model configuration
    model_name = "google/flan-t5-small"
    max_input_length = 128  # Max length for ingredient queries
    max_target_length = 256  # Max length for recipe instructions (reduced for CPU efficiency)
    
    print(f"\n[1/6] Loading model and tokenizer: {model_name}")
    print("This will download the model on first run (~300MB)...")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    print(f"✓ Model loaded: {model_name}")
    print(f"  Parameters: ~80M")
    print(f"  Model size: ~300MB")
    
    # Load datasets
    print(f"\n[2/6] Loading training data...")
    train_dataset = RecipeDataset(str(train_path))
    val_dataset = RecipeDataset(str(val_path))
    
    print(f"✓ Training examples: {len(train_dataset.data)}")
    print(f"✓ Validation examples: {len(val_dataset.data)}")
    
    # Convert to Hugging Face datasets
    print(f"\n[3/6] Preparing datasets...")
    train_hf = train_dataset.to_hf_dataset()
    val_hf = val_dataset.to_hf_dataset()
    
    # Tokenize datasets
    print(f"Tokenizing data (max input: {max_input_length}, max output: {max_target_length})...")
    tokenized_train = train_hf.map(
        lambda x: preprocess_function(x, tokenizer, max_input_length, max_target_length),
        batched=True,
        remove_columns=['input', 'output']
    )
    tokenized_val = val_hf.map(
        lambda x: preprocess_function(x, tokenizer, max_input_length, max_target_length),
        batched=True,
        remove_columns=['input', 'output']
    )
    
    print(f"✓ Datasets tokenized and ready")
    
    # Training arguments - Optimized for CPU
    print(f"\n[4/6] Configuring training parameters (CPU-optimized)...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        
        # Training hyperparameters
        num_train_epochs=5,                     # Reduced to prevent overfitting
        learning_rate=5e-5,                     # Learning rate
        
        # Batch sizes (small for CPU)
        per_device_train_batch_size=4,          # Small batch size for CPU
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,          # Accumulate gradients (effective batch: 4*4=16)
        
        # Evaluation and saving
        eval_strategy="no",                     # Disable evaluation to save disk space
        save_strategy="no",                     # Don't save checkpoints during training (save only at end)
        save_total_limit=1,                     # Keep only 1 final checkpoint
        load_best_model_at_end=False,          # Don't load best model (we save at end anyway)
        save_only_model=True,                   # Only save model weights, not optimizer state
        
        # Performance
        fp16=False,                             # No mixed precision on CPU
        dataloader_num_workers=0,              # 0 for CPU
        
        # Logging
        logging_steps=50,                       # Log every 50 steps
        report_to="none",                       # Disable wandb/tensorboard
        
        # Generation settings for evaluation
        predict_with_generate=True,
        generation_max_length=max_target_length,
        
        # Other settings
        warmup_steps=50,                        # Warmup steps for gradual learning rate increase
        weight_decay=0.01,                      # Regularization
        push_to_hub=False,                      # Don't push to HF Hub
    )
    
    print(f"✓ Training configuration:")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"  Learning rate: {training_args.learning_rate}")
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # Initialize trainer
    print(f"\n[5/6] Initializing Trainer...")
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    
    print(f"✓ Trainer initialized")
    
    # Start training
    print(f"\n[6/6] Starting training...")
    print("=" * 70)
    print("⏳ This will take approximately 45-90 minutes on CPU")
    print("   You can monitor progress below:")
    print("=" * 70)
    
    try:
        train_result = trainer.train()
        
        print("\n" + "=" * 70)
        print("✅ Training Complete!")
        print("=" * 70)
        print(f"Final training loss: {train_result.training_loss:.4f}")
        print(f"Training time: {train_result.metrics['train_runtime']:.2f} seconds")
        print(f"Samples per second: {train_result.metrics['train_samples_per_second']:.2f}")
        
        # Save final model
        print(f"\n[7/7] Saving final model to {output_dir}...")
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        
        print(f"✓ Model saved successfully!")
        print(f"\nModel files:")
        print(f"  - {output_dir / 'config.json'}")
        print(f"  - {output_dir / 'pytorch_model.bin'}")
        print(f"  - {output_dir / 'tokenizer_config.json'}")
        
        # Run final evaluation
        print(f"\nSkipping evaluation to save disk space...")
        print(f"Model training complete!")
        
        print("\n" + "=" * 70)
        print("Next Steps:")
        print("=" * 70)
        print("1. Start API server: uvicorn api.app:app --reload")
        print("2. Start UI: streamlit run ui/app.py")
        print("3. Test with ingredients like: 'eggs, onions' or 'chicken, garlic'")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted by user")
        print("Partial model may be saved in checkpoints")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
