#!/usr/bin/env python
# coding: utf-8

# # Deep Past Initiative – Machine Translation (Training Notebook with R-Drop)
# 
# This notebook fine-tunes **ByT5** with **R-Drop (Regularized Dropout)** for the Kaggle Deep Past competition.
# 
# Main ideas:
# - Use **ByT5** to handle noisy Akkadian transliterations at the character level
# - Perform sentence-level training
# - Fine-tune using HuggingFace `Seq2SeqTrainer` enhanced with **R-Drop** (symmetric KL divergence regularization over sub-network dropout samples)
# - Isolated R-Drop training (omitting EMA, PGD, and other auxiliary techniques) to evaluate the standalone effect of R-Drop on the model
# - Automatically evaluate validation metrics (chrF) and export trained model weights for inference

# In[ ]:





# In[ ]:





# In[ ]:


# get_ipython().system('pip install evaluate sacrebleu')


# In[ ]:


import os
import gc
import re
import time
import contextlib
from typing import Dict, Optional, List, Union
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)
try:
    from transformers.trainer_utils import speed_metrics
except ImportError:
    def speed_metrics(prefix, start_time, num_samples=None, num_steps=None):
        runtime = time.time() - start_time
        result = {f"{prefix}_runtime": round(runtime, 4)}
        if num_samples is not None and runtime > 0:
            result[f"{prefix}_samples_per_second"] = round(num_samples / runtime, 3)
        return result
from sentence_transformers import SentenceTransformer, util
import evaluate


# In[ ]:


class Config:
    # Akkadian transliteration contains a lot of noise and many unknown words, so
    # ByT5, which processes text at the character (byte) level rather than the word level, is the strongest choice.
    
    notebook = "/kaggle/input/notebooks/shwesh/dpc-post-comp-generic-train"
    notebook = None
    # notebook = "/kaggle/input/notebooks/shwesh/dpc-mask-fill-pretrain-2"
    # notebook = "/kaggle/input/notebooks/shwesh/dpc-mask-fill-pretrain-3-englishless"
    MODEL_NAME = f"{notebook}/byt5-akkadian-model/" 
    use_local_files = True
    if not notebook:
        MODEL_NAME = "google/byt5-small" 
        use_local_files = False
    
    # ByT5 tends to produce longer token sequences, but 512 tokens is enough at the sentence level.
    MAX_LENGTH = 512
    
    BATCH_SIZE = 8       # Adjust depending on GPU memory (on a P100 you can usually go with 8–16).
    EPOCHS = 4
    LEARNING_RATE = 2e-4
    OUTPUT_DIR = "./byt5-akkadian-model"

    # ===== R-Drop Settings (referenced from dpc-t5-train) =====
    RDROP_ALPHA = 0.8              # Weight for symmetric KL divergence loss (0.0 to disable, typically 0.5 ~ 1.0)


# In[ ]:


# Fix the seed (for reproducibility).
def seed_everything(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    
seed_everything()


# In[ ]:


# INPUT_DIR = "/kaggle/input/deep-past-initiative-machine-translation"
# train_df = pd.read_csv(f"{INPUT_DIR}/train.csv")
# test_df = pd.read_csv(f"{INPUT_DIR}/test.csv")

INPUT_DIR = "./akkadian-v9-experi-dataset"
train_df = pd.read_json(f"{INPUT_DIR}/train.json")
# test_df = pd.read_json(f"{INPUT_DIR}/eval.json") #Use this in inference.


# In[ ]:


print(f"Original Train Data: {len(train_df)} docs")
print(train_df)


# In[ ]:


def simple_sentence_aligner(df):
    """
    【戦略の肝】
    Trainデータの「文書(複数文)」を、Testデータと同じ「文(1文)」に分割します。
    ここでは「英語の文数」と「アッカド語の行数」が一致する場合のみ分割する
    というヒューリスティック（簡易ルール）を使います。
    """
    aligned_data = []
    
    for idx, row in df.iterrows():
        src = str(row['transliteration'])
        tgt = str(row['translation'])
        
        # Split the English text by sentence-ending punctuation.
        tgt_sents = [t.strip() for t in re.split(r'(?<=[.!?])\s+', tgt) if t.strip()]
        
        # Assume the Akkadian text is often separated by newlines and split accordingly.
        src_lines = [s.strip() for s in src.split('\n') if s.strip()]
        
        # If the counts match, trust it as 1-to-1 pairs and use the split version.
        if len(tgt_sents) > 1 and len(tgt_sents) == len(src_lines):
            for s, t in zip(src_lines, tgt_sents):
                if len(s) > 3 and len(t) > 3: # Remove junk/noisy data.
                    aligned_data.append({'transliteration': s, 'translation': t})
        else:
            # If splitting fails (counts don't match), keep the original document pair as-is (safe fallback).
            aligned_data.append({'transliteration': src, 'translation': tgt})
            
    return pd.DataFrame(aligned_data)


# In[ ]:


# # Run data augmentation.
# train_expanded = simple_sentence_aligner(train_df)
# print(f"Expanded Train Data: {len(train_expanded)} sentences (Alignment applied)")
# print(train_expanded.head())
train_expanded = train_df


# In[ ]:





# Convert to Hugging Face Dataset format & split into Train/Val.
dataset = Dataset.from_pandas(train_expanded)
# Create a validation set with test_size=0.1.
split_datasets = dataset.train_test_split(test_size=0.1, seed=42)
# After splitting, the keys are 'train' and 'test' (we'll use 'test' as validation).


# In[ ]:


# ==========================================
# 3. Tokenization & preprocessing
# ==========================================
tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME, local_files_only=Config.use_local_files)

# Fix the corresponding section in dpc-starter-train.
PREFIX = "translate Akkadian to English: "

def preprocess_function(examples):
    inputs = [PREFIX + str(ex) for ex in examples["source"]]
    targets = [str(ex) for ex in examples["target"]]
    
    model_inputs = tokenizer(inputs, max_length=Config.MAX_LENGTH, truncation=True)
    labels = tokenizer(targets, max_length=Config.MAX_LENGTH, truncation=True)
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_train = split_datasets["train"].map(preprocess_function, batched=True)
tokenized_val = split_datasets["test"].map(preprocess_function, batched=True)


# # =====================================================================
# # 3.5. R-Drop Regularization & RDropSeq2SeqTrainer
# # =====================================================================
# # R-Drop (Regularized Dropout) feeds each training input through the model twice
# # to sample two distinct sub-networks via dropout. It minimizes the task cross-entropy
# # loss for both passes along with a symmetric KL divergence loss between the two output
# # probability distributions, regularizing the model against parameter inconsistency.

# In[ ]:


# =====================================================================
# R-Drop Regularization & RDropSeq2SeqTrainer (R-Drop Only)
# =====================================================================

def _sym_kl_with_mask(logits1: torch.Tensor, logits2: torch.Tensor, labels: Optional[torch.Tensor] = None, ignore_index: int = -100, eps: float = 1e-8) -> torch.Tensor:
    """
    Symmetric KL divergence with masking for ignore_index (padding tokens).
    Referenced from dpc-t5-train.ipynb.
    
    KL(p1 || p2) + KL(p2 || p1)
    """
    # Cast to fp32 for numerical stability
    logits1 = logits1.float()
    logits2 = logits2.float()

    # Softmax with clamp and re-normalization to prevent log(0) or 0 * inf
    p1 = torch.softmax(logits1, dim=-1).clamp_min(eps)
    p2 = torch.softmax(logits2, dim=-1).clamp_min(eps)
    p1 = p1 / p1.sum(dim=-1, keepdim=True)
    p2 = p2 / p2.sum(dim=-1, keepdim=True)

    logp1 = torch.log(p1)
    logp2 = torch.log(p2)

    # KL(p1||p2) + KL(p2||p1)
    kl_12 = (p1 * (logp1 - logp2)).sum(-1)   # [bs, seq]
    kl_21 = (p2 * (logp2 - logp1)).sum(-1)   # [bs, seq]
    kl = 0.5 * (kl_12 + kl_21)

    if labels is None:
        out = kl.mean()
    else:
        mask = labels.ne(ignore_index).float()
        denom = mask.sum().clamp_min(1.0)
        out = (kl * mask).sum() / denom

    if not torch.isfinite(out):
        out = out.new_zeros(())
    return out


class RDropSeq2SeqTrainer(Seq2SeqTrainer):
    """
    Seq2SeqTrainer with R-Drop (Regularized Dropout) loss.
    Referenced from dpc-t5-train.ipynb with EMA and PGD removed to isolate R-Drop.
    """
    def __init__(
        self,
        *args,
        rdrop_alpha: float = 0.8,
        **kwargs
    ):
        # Handle tokenizer / processing_class cross-version compatibility
        tok = kwargs.pop("processing_class", None) or kwargs.pop("tokenizer", None)
        try:
            super().__init__(*args, processing_class=tok, **kwargs)
        except TypeError:
            super().__init__(*args, tokenizer=tok, **kwargs)

        self.rdrop_alpha = float(rdrop_alpha)

    def is_world_process_zero(self) -> bool:
        if hasattr(super(), "is_world_process_zero"):
            return super().is_world_process_zero()
        rank = int(os.environ.get("RANK", "-1"))
        return rank in (-1, 0)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels", None)

        # Standard loss during evaluation, if labels missing, or if R-Drop is disabled
        if (not model.training) or (labels is None) or (self.rdrop_alpha <= 0):
            try:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            except TypeError:
                return super().compute_loss(model, inputs, return_outputs=return_outputs)

        # 2 forward passes with independent dropout masks
        outputs1 = model(**inputs)
        outputs2 = model(**inputs)

        # Cross-entropy loss for both passes
        if self.label_smoother is not None:
            ce1 = self.label_smoother(outputs1, labels)
            ce2 = self.label_smoother(outputs2, labels)
        else:
            ce1 = outputs1["loss"] if isinstance(outputs1, dict) else outputs1.loss
            ce2 = outputs2["loss"] if isinstance(outputs2, dict) else outputs2.loss

        ce = 0.5 * (ce1 + ce2)

        # Logits for symmetric KL divergence
        logits1 = outputs1["logits"] if isinstance(outputs1, dict) else outputs1.logits
        logits2 = outputs2["logits"] if isinstance(outputs2, dict) else outputs2.logits

        kl = _sym_kl_with_mask(logits1.float(), logits2.float(), labels, ignore_index=-100)

        loss = ce + self.rdrop_alpha * kl

        if return_outputs:
            return loss, outputs1
        return loss

# Backward-compatible aliases
AdvSeq2SeqTrainer = RDropSeq2SeqTrainer
EMASeq2SeqTrainer = RDropSeq2SeqTrainer


# In[ ]:


# ==========================================
# 4. Model training (fine-tuning with R-Drop)
# ==========================================
gc.collect()
torch.cuda.empty_cache()
model = AutoModelForSeq2SeqLM.from_pretrained(Config.MODEL_NAME, local_files_only=Config.use_local_files)
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# Metric (chrF++ is part of the competition metric and measures character-level precision/overlap).
metric = evaluate.load("chrf")

def _sanitize_ids(x, pad_id: int):
    x = np.asarray(x)
    return np.where(x < 0, pad_id, x)

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    
    pad_id = tokenizer.pad_token_id or 0
    preds = _sanitize_ids(preds, pad_id)
    labels = _sanitize_ids(labels, pad_id)
    
    try:
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    except Exception as e:
        print(f"Error decoding preds/labels: {e}")
        return {"chrf": 0.0}
    
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [[label.strip()] for label in decoded_labels]
    
    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    return {"chrf": result["score"]}

args = Seq2SeqTrainingArguments(
    output_dir=Config.OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=Config.LEARNING_RATE,
    
    # === Key fixes ===
    fp16=False,                     # ★Set to False to prevent a NaN error (required).
    per_device_train_batch_size=4,  # ★fp32 uses more memory, so reduce the batch size (8 -> 4).
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,  # ★To compensate, accumulate gradients to keep the effective batch size at 8.
    # ======================
    
    weight_decay=0.01,
    save_total_limit=2,
    num_train_epochs=Config.EPOCHS,
    predict_with_generate=True,
    generation_max_length=256,
    generation_num_beams=1,
    logging_steps=10,               # Inspect logs in more detail.
    report_to="none"
)

trainer = RDropSeq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,

    # ===== R-Drop Settings =====
    rdrop_alpha=Config.RDROP_ALPHA,
)

print(f"Starting Training with R-Drop (alpha={Config.RDROP_ALPHA})...")
trainer.train()


# In[ ]:


# --- Save Model ---
# Important: the model saved here will be loaded in downstream inference notebooks.
trainer.save_model(Config.OUTPUT_DIR)
tokenizer.save_pretrained(Config.OUTPUT_DIR)
print(f"Model successfully saved to {Config.OUTPUT_DIR}")

