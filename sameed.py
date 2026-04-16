# =============================================================
# Install (uncomment in Kaggle if needed)
# !pip install -q unsloth trl peft accelerate bitsandbytes datasets
# =============================================================

import json
import torch
from datasets import Dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments

# =============================================================
# 1. LOAD & VALIDATE DATASET
# =============================================================
print("1. Loading Dataset...")

with open("/kaggle/input/datasets/sameedsiddiqui0347/car-repair-dataset/car_repair_100_qa.json", "r") as f:
    train_data = json.load(f)

# Basic schema validation
assert "question" in train_data[0], "Missing 'question' field"
assert "answer" in train_data[0], "Missing 'answer' field"

# Convert to HF dataset
dataset = Dataset.from_list(train_data)

# Train / Test split (important for evaluation later)
dataset = dataset.train_test_split(test_size=0.1)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]

print("Dataset loaded and split ✅")

# =============================================================
# 2. LOAD MODEL
# =============================================================
print("2. Loading Model...")

max_seq_length = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-2b-it-bnb-4bit",
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
    device_map="auto",  # safer than forcing GPU 0
)

EOS_TOKEN = tokenizer.eos_token

print("Model loaded successfully ✅")

# =============================================================
# 3. FORMAT DATASET
# =============================================================
print("3. Formatting Dataset...")

def formatting_prompts_func(examples):
    texts = []
    for q, a in zip(examples["question"], examples["answer"]):
        text = f"<start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n{a}<end_of_turn>"
        
        # Safe EOS handling
        if not text.endswith(EOS_TOKEN):
            text += EOS_TOKEN
            
        texts.append(text)
    return {"text": texts}

train_dataset = train_dataset.map(formatting_prompts_func, batched=True)
eval_dataset = eval_dataset.map(formatting_prompts_func, batched=True)

# Sanity check
print("\n--- SAMPLE ---")
print(train_dataset[0]["text"])
print("--------------\n")

print("Dataset formatted ✅")

# =============================================================
# 4. APPLY LoRA
# =============================================================
print("4. Applying LoRA...")

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj","k_proj","v_proj","o_proj",
        "gate_proj","up_proj","down_proj"
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

print("LoRA applied ✅")

# =============================================================
# 5. TRAINING CONFIG
# =============================================================
training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=10,
    num_train_epochs=4,
    learning_rate=2e-4,

    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),

    logging_steps=5,
    evaluation_strategy="epoch",   # enables eval
    save_strategy="epoch",
    save_total_limit=2,

    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",

    seed=3407,
    output_dir="outputs",
    report_to="none",
)

# =============================================================
# 6. TRAINER
# =============================================================
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    packing=False,
    args=training_args,
)

# =============================================================
# 7. TRAIN
# =============================================================
print("🚀 Starting Training...")
trainer.train()

# =============================================================
# 8. SAVE MODEL
# =============================================================
print("Saving model...")

model.save_pretrained("/kaggle/working/lora_car_expert")
tokenizer.save_pretrained("/kaggle/working/lora_car_expert")

print("✅ Model saved successfully!")