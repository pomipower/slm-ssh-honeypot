import torch
from datasets import Dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

print("=========================================")
print("SLM-Powered SSH Honeypot: Training Script")
print("=========================================")

# 1. Load Model
print("\n[1/4] Loading Qwen-2.5-Coder 7B (4-bit)...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-Coder-7B-Instruct",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

# 2. Attach Adapters
print("\n[2/4] Attaching LoRA Adapters...")
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none",    
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 3. Prepare Dataset
print("\n[3/4] Preparing Dataset from local file...")
from datasets import load_dataset

# Load the 100-row generated dataset
dataset = load_dataset("json", data_files="data/training_logs.jsonl", split="train")

tokenizer = get_chat_template(tokenizer, chat_template="chatml")

def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
    return { "text" : texts }

dataset = dataset.map(formatting_prompts_func, batched=True)

# 4. Train and Save
print("\n[4/4] Starting Training on GPU...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    dataset_num_proc = 2,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = 60, # Increased for the real hardware
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 5,
        optim = "adamw_8bit",
        output_dir = "outputs",
    ),
)

trainer.train()

print("\nSaving Fine-Tuned Model...")
model.save_pretrained("honeypot_lora_model") # Saves the new brain
tokenizer.save_pretrained("honeypot_lora_model")

print("=========================================")
print("SUCCESS: Model trained and saved locally!")
print("=========================================")