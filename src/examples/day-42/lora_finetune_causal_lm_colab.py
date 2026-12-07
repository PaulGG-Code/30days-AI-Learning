"""
Lesson 42 Example 3 (heavy): LoRA fine-tuning of a small causal language model

NOT runnable in the browser: it needs PyTorch, transformers and peft, and it
downloads a pretrained model. Copy it into Google Colab and run this first:

    !pip install -q transformers peft

What it does:
  1. loads a small pretrained GPT-style model (distilgpt2, about 82 million weights)
  2. shows what it writes for a prompt BEFORE fine-tuning
  3. freezes the model and adds LoRA adapters to its attention layers
  4. fine-tunes ONLY the adapters on a small text with a very regular format
  5. shows what it writes AFTER fine-tuning, and the validation loss before and after
  6. saves the adapter (a small file) and shows how to merge it into the model

The task: make the model write expedition log entries in one fixed format.
A consistent format is exactly the kind of BEHAVIOUR that fine-tuning is good at teaching.
It runs on a CPU in a few minutes and on a free Colab GPU in well under a minute.
"""
import os
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "distilgpt2"     # a small, long-established model; any GPT-2-style model works
block_size = 64               # tokens per training window
batch_size = 8
train_steps = 200
learning_rate = 5e-4          # LoRA tolerates a higher learning rate than full fine-tuning
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
random.seed(0)

# --- 1. The pretrained model and its tokeniser ---------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
total_weights = sum(p.numel() for p in model.parameters())
print(f"Loaded {MODEL_NAME}: {total_weights:,} weights, device: {device}")

# --- The fine-tuning text: 240 log entries, all in the same format ----------------------
weather = ["clear and cold", "light rain", "heavy fog", "strong wind from the north",
           "warm and still", "snow on the high ground", "low cloud", "bright sun"]
terrain = ["the river valley", "the pine forest", "the stone bridge", "the high pass",
           "the salt marsh", "the old road", "the lake shore", "the dry plateau"]
notes = ["The apprentice mended the lantern.", "We filled the water skins.",
         "The map was wrong about the ford.", "We met no other travellers.",
         "The mules were restless all day.", "We made camp before dark.",
         "The explorer sketched the ridge line.", "We lost an hour to a fallen tree."]
entries = []
for day in range(1, 241):
    entries.append(
        f"Expedition log, day {day}. Weather: {random.choice(weather)}. "
        f"Route: through {random.choice(terrain)}. Distance: {random.randint(6, 24)} km. "
        f"Note: {random.choice(notes)}"
    )
random.shuffle(entries)
text = "\n".join(entries)
print("Example entry:", entries[0])

ids = tokenizer(text, return_tensors="pt").input_ids[0]      # the whole text as one row of token ids
n_train = int(0.9 * len(ids))
train_ids, val_ids = ids[:n_train], ids[n_train:]            # the last 10% is held out
print(f"Fine-tuning text: {len(ids):,} tokens ({len(train_ids):,} train, {len(val_ids):,} validation)")


def get_batch(source):
    """Random windows of block_size tokens (the same idea as in lesson 41)."""
    starts = torch.randint(len(source) - block_size, (batch_size,))
    return torch.stack([source[s:s + block_size] for s in starts]).to(device)


@torch.no_grad()
def validation_loss(n_batches=10):
    model.eval()
    # Passing labels=input_ids makes the model compute the next-token cross-entropy itself
    # (it shifts the labels by one position internally).
    losses = [model(input_ids=x, labels=x).loss.item() for x in (get_batch(val_ids) for _ in range(n_batches))]
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def write(prompt, max_new_tokens=45):
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,     # GPT-2 has no padding token; this silences a warning
    )
    model.train()
    return tokenizer.decode(out[0], skip_special_tokens=True)


prompt = "Expedition log, day 300."
# --- 2. Before fine-tuning ----------------------------------------------------------------
loss_before = validation_loss()
print(f"\nBEFORE fine-tuning: validation loss {loss_before:.3f}")
print("  ", write(prompt).replace("\n", " "))

# --- 3. Freeze the model and add LoRA adapters ------------------------------------------------
lora_config = LoraConfig(
    r=8,                          # the rank of the update B @ A
    lora_alpha=16,                # the update is scaled by lora_alpha / r (here 2)
    lora_dropout=0.05,            # dropout on the adapter's input, a little regularisation
    target_modules=["c_attn"],    # GPT-2's name for the layer that makes queries, keys and values
    fan_in_fan_out=True,          # GPT-2 stores this layer's weights transposed; peft needs to know
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)      # freezes every original weight, adds A and B
model.print_trainable_parameters()             # expect well under 1% trainable

# --- 4. Fine-tune: only the adapter weights receive gradients -----------------------------------
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
model.train()
for step in range(1, train_steps + 1):
    x = get_batch(train_ids)
    loss = model(input_ids=x, labels=x).loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer.step()
    if step % 50 == 0:
        print(f"step {step:>3}: training loss {loss.item():.3f}, validation loss {validation_loss():.3f}")

# --- 5. After fine-tuning ---------------------------------------------------------------------------
print(f"\nAFTER fine-tuning: validation loss {validation_loss():.3f} (before: {loss_before:.3f})")
for _ in range(2):
    print("  ", write(prompt).replace("\n", " "))

# --- 6. Save the adapter, then merge it -----------------------------------------------------------------
adapter_dir = "expedition-log-lora"
model.save_pretrained(adapter_dir)             # saves ONLY the adapter weights and their config
adapter_bytes = sum(os.path.getsize(os.path.join(adapter_dir, name)) for name in os.listdir(adapter_dir))
print(f"\nAdapter saved to '{adapter_dir}': {adapter_bytes / 1e6:.2f} MB on disk.")
print(f"The full model at 32 bits per weight would be about {total_weights * 4 / 1e6:.0f} MB.")

# To use the adapter later: load the base model again, then
#     from peft import PeftModel
#     model = PeftModel.from_pretrained(base_model, adapter_dir)
# Or fold the update into the base weights, which gives an ordinary model with no extra layers:
merged = model.merge_and_unload()
print("Merged model type:", type(merged).__name__)

# Going further (not run here): on a GPU, large models are often loaded with 4-bit or 8-bit
# quantised weights (the bitsandbytes library) and LoRA adapters are trained on top of them.
