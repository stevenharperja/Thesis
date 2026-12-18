#!/usr/bin/env python
# coding: utf-8

# # Deep Past Initiative – Machine Translation (Training Notebook with PGD)
# 
# This notebook fine-tunes **ByT5** with **Projected Gradient Descent (PGD)** adversarial training for the Kaggle Deep Past competition.
# 
# Main ideas:
# - Use **ByT5** to handle noisy Akkadian transliterations at the character level
# - Perform sentence-level training
# - Fine-tune using HuggingFace `Seq2SeqTrainer` enhanced with **PGD** (adversarial perturbation on input embeddings)
# - Evaluate model on validation set with chrF metric
# - Export trained model weights for inference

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

    # ===== PGD (on embeddings) Settings (referenced from dpc-t5-train) =====
    PGD_ENABLE = True
    PGD_STEPS = 3                  # Number of ascent steps K (typically 3~5)
    PGD_EPS = 0.5                  # Perturbation ball radius (L2 norm)
    PGD_ALPHA = 0.2                # Step size per ascent step (L2 norm)
    PGD_ATTACK_DECODER = False     # False to perturb encoder embeddings only (standard for ByT5/T5)
    PGD_LOSS_WEIGHT = 1.0 / PGD_STEPS  # Weight for adversarial loss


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
# # 3.5. PGD Adversarial Training & PGDSeq2SeqTrainer
# # =====================================================================
# # Projected Gradient Descent (PGD) perturbs embedding representations during training iterations
# # to make model representations robust against noise and adversarial shifts.
# # Adapted from dpc-t5-train.ipynb with EMA and R-Drop removed to isolate the PGD effect.

# In[ ]:


# =====================================================================
# PGD Adversarial Training & PGDSeq2SeqTrainer (PGD Only)
# =====================================================================

def _shift_right_labels(labels: torch.LongTensor, pad_token_id: int, decoder_start_token_id: int):
    """
    T5 shift_right: decoder_input_ids[:, 0] = decoder_start_token_id
    """
    if labels is None:
        return None
    x = labels.clone()
    x = x.masked_fill(x.eq(-100), pad_token_id)
    shifted = x.new_zeros(x.shape)
    shifted[:, 1:] = x[:, :-1]
    shifted[:, 0] = decoder_start_token_id
    return shifted


def _make_mask_from_ids(input_ids: torch.LongTensor, pad_token_id: int, attention_mask=None, dtype=None):
    # shape [bs, seq, 1] float mask (pad == 0)
    if attention_mask is None:
        m = input_ids.ne(pad_token_id).to(dtype if dtype is not None else torch.float32)
    else:
        m = attention_mask.to(dtype if dtype is not None else torch.float32)
    return m.unsqueeze(-1)


def _l2_project_per_sample(delta: torch.Tensor, eps: float):
    # delta: [bs, seq, dim]
    bs = delta.size(0)
    flat = delta.view(bs, -1)
    norm = torch.norm(flat, p=2, dim=1, keepdim=True).clamp_min(1e-12)  # [bs, 1]
    factor = torch.clamp(eps / norm, max=1.0)  # [bs, 1]
    return (flat * factor).view_as(delta)


def _pgd_init_delta(embeds: torch.Tensor, mask: torch.Tensor, eps: float):
    """
    embeds: [bs, seq, dim]
    mask:   [bs, seq, 1]  (pad is 0)
    """
    delta = torch.empty_like(embeds).uniform_(-1.0, 1.0) * mask
    delta = _l2_project_per_sample(delta, eps)
    return delta.detach()


def _pgd_update_delta(delta: torch.Tensor, grad: torch.Tensor, mask: torch.Tensor, eps: float, alpha: float):
    # L2 PGD ascent: delta = Proj_{||.||<=eps}(delta + alpha * g/||g||)
    bs = delta.size(0)
    g = (grad * mask)
    g_flat = g.view(bs, -1)
    g_norm = torch.norm(g_flat, p=2, dim=1, keepdim=True).clamp_min(1e-12)  # [bs, 1]
    step = (alpha * (g_flat / g_norm)).view_as(delta)
    delta = (delta + step) * mask
    delta = _l2_project_per_sample(delta, eps)
    return delta.detach()


class PGDSeq2SeqTrainer(Seq2SeqTrainer):
    """
    Seq2SeqTrainer with Projected Gradient Descent (PGD) adversarial training on embeddings.
    Referenced from dpc-t5-train.ipynb with EMA and R-Drop removed to isolate PGD.
    """
    def __init__(
        self,
        *args,
        pgd_enable: bool = True,
        pgd_steps: int = 3,
        pgd_eps: float = 0.5,
        pgd_alpha: float = 0.2,
        pgd_attack_decoder: bool = False,
        pgd_loss_weight: float = 1.0 / 3.0,
        **kwargs
    ):
        # Handle tokenizer / processing_class cross-version compatibility
        tok = kwargs.pop("processing_class", None) or kwargs.pop("tokenizer", None)
        try:
            super().__init__(*args, processing_class=tok, **kwargs)
        except TypeError:
            super().__init__(*args, tokenizer=tok, **kwargs)

        self.pgd_enable = bool(pgd_enable)
        self.pgd_steps  = int(pgd_steps)
        self.pgd_eps    = float(pgd_eps)
        self.pgd_alpha  = float(pgd_alpha)
        self.pgd_attack_decoder = bool(pgd_attack_decoder)
        self.pgd_loss_weight = float(pgd_loss_weight)

        # Initialize pad token id
        self.pad_id = None
        if getattr(self, "processing_class", None) is not None:
            self.pad_id = getattr(self.processing_class, "pad_token_id", None)
        elif getattr(self, "tokenizer", None) is not None:
            self.pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if self.pad_id is None:
            base = self.model.module if hasattr(self.model, "module") else self.model
            self.pad_id = getattr(base.config, "pad_token_id", 0)

    def is_world_process_zero(self) -> bool:
        if hasattr(super(), "is_world_process_zero"):
            return super().is_world_process_zero()
        rank = int(os.environ.get("RANK", "-1"))
        return rank in (-1, 0)

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)

        # Context manager for loss computation across transformers versions
        loss_ctx = self.compute_loss_context_manager() if hasattr(self, "compute_loss_context_manager") else contextlib.nullcontext()

        # ========= 1) Calculate clean loss (no backward yet) =========
        with loss_ctx:
            clean_loss = self.compute_loss(model, inputs)

        adv_loss_final = None

        # ========= 2) PGD: compute adversarial perturbation on embeddings =========
        if self.pgd_enable and self.pgd_steps > 0:
            base = model.module if hasattr(model, "module") else model
            emb_layer = base.get_input_embeddings()

            input_ids = inputs.get("input_ids", None)
            attention_mask = inputs.get("attention_mask", None)
            labels = inputs.get("labels", None)
            if input_ids is None or labels is None:
                total_loss = clean_loss
                if getattr(self.args, "n_gpu", 1) > 1 and hasattr(total_loss, "mean"):
                    total_loss = total_loss.mean()
                total_loss = total_loss / self.args.gradient_accumulation_steps
                if hasattr(self, "accelerator"):
                    self.accelerator.backward(total_loss)
                else:
                    total_loss.backward()
                return total_loss.detach()

            pad_id = self.pad_id if self.pad_id is not None else 0
            decoder_start = getattr(base.config, "decoder_start_token_id", pad_id)
            if decoder_start is None:
                decoder_start = pad_id

            decoder_input_ids = inputs.get("decoder_input_ids", None)
            if decoder_input_ids is None:
                decoder_input_ids = _shift_right_labels(labels, pad_id, decoder_start)

            decoder_attention_mask = inputs.get("decoder_attention_mask", None)
            if decoder_attention_mask is None and decoder_input_ids is not None:
                decoder_attention_mask = decoder_input_ids.ne(pad_id)

            # Get clean embeddings
            with torch.no_grad():
                enc_embeds = emb_layer(input_ids)
                enc_mask = _make_mask_from_ids(
                    input_ids, pad_id, attention_mask=attention_mask, dtype=enc_embeds.dtype
                )

                if self.pgd_attack_decoder and decoder_input_ids is not None:
                    dec_embeds = emb_layer(decoder_input_ids)
                    dec_mask = decoder_attention_mask.to(dec_embeds.dtype).unsqueeze(-1) if decoder_attention_mask is not None else torch.ones_like(dec_embeds[:, :, :1])
                else:
                    dec_embeds, dec_mask = None, None

            # Initialize delta perturbations within L2 ball
            delta_enc = _pgd_init_delta(enc_embeds, enc_mask, self.pgd_eps)
            delta_dec = _pgd_init_delta(dec_embeds, dec_mask, self.pgd_eps) if (self.pgd_attack_decoder and dec_embeds is not None) else None

            # Disable parameter gradients during internal PGD ascent loop
            _params = list(base.parameters())
            _req = [p.requires_grad for p in _params]
            for p in _params:
                p.requires_grad_(False)

            # PGD ascent loop (K steps)
            for _ in range(self.pgd_steps):
                delta_enc.requires_grad_(True)
                if self.pgd_attack_decoder and delta_dec is not None:
                    delta_dec.requires_grad_(True)

                adv_inputs = dict(inputs)
                adv_inputs.pop("input_ids", None)
                adv_inputs["inputs_embeds"] = enc_embeds + delta_enc
                adv_inputs["attention_mask"] = attention_mask

                if self.pgd_attack_decoder and delta_dec is not None:
                    adv_inputs.pop("decoder_input_ids", None)
                    adv_inputs["decoder_inputs_embeds"] = dec_embeds + delta_dec
                    if decoder_attention_mask is not None:
                        adv_inputs["decoder_attention_mask"] = decoder_attention_mask
                elif decoder_input_ids is not None:
                    adv_inputs["decoder_input_ids"] = decoder_input_ids

                with loss_ctx:
                    adv_loss = self.compute_loss(model, adv_inputs)

                if getattr(self.args, "n_gpu", 1) > 1 and hasattr(adv_loss, "mean"):
                    adv_loss = adv_loss.mean()

                grad_targets = [delta_enc] + ([delta_dec] if (self.pgd_attack_decoder and delta_dec is not None) else [])
                grads = torch.autograd.grad(
                    adv_loss.float(),
                    grad_targets,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )

                grad_enc = grads[0]
                grad_dec = grads[1] if (self.pgd_attack_decoder and delta_dec is not None) else None

                with torch.no_grad():
                    if grad_enc is not None:
                        delta_enc = _pgd_update_delta(
                            delta_enc.detach(), grad_enc.detach(),
                            enc_mask, self.pgd_eps, self.pgd_alpha
                        )
                    else:
                        delta_enc = delta_enc.detach()

                    if self.pgd_attack_decoder and delta_dec is not None:
                        if grad_dec is not None:
                            delta_dec = _pgd_update_delta(
                                delta_dec.detach(), grad_dec.detach(),
                                dec_mask, self.pgd_eps, self.pgd_alpha
                            )
                        else:
                            delta_dec = delta_dec.detach()

            # Restore model parameter requires_grad
            for p, r in zip(_params, _req):
                p.requires_grad_(r)
            del _params, _req

            # ========= 3) Final forward with worst-case adversarial perturbation =========
            adv_inputs = dict(inputs)
            adv_inputs.pop("input_ids", None)
            adv_inputs["inputs_embeds"] = enc_embeds + delta_enc
            adv_inputs["attention_mask"] = attention_mask
            if self.pgd_attack_decoder and delta_dec is not None:
                adv_inputs.pop("decoder_input_ids", None)
                adv_inputs["decoder_inputs_embeds"] = dec_embeds + delta_dec
                if decoder_attention_mask is not None:
                    adv_inputs["decoder_attention_mask"] = decoder_attention_mask
            elif decoder_input_ids is not None:
                adv_inputs["decoder_input_ids"] = decoder_input_ids

            with loss_ctx:
                adv_loss_final = self.compute_loss(model, adv_inputs)

        # ========= 4) Combined backward =========
        total_loss = clean_loss
        if adv_loss_final is not None:
            total_loss = total_loss + (self.pgd_loss_weight * adv_loss_final)

        if getattr(self.args, "n_gpu", 1) > 1 and hasattr(total_loss, "mean"):
            total_loss = total_loss.mean()

        total_loss = total_loss / self.args.gradient_accumulation_steps
        if hasattr(self, "accelerator"):
            self.accelerator.backward(total_loss)
        else:
            total_loss.backward()

        return total_loss.detach()

# Backward-compatible aliases
AdvSeq2SeqTrainer = PGDSeq2SeqTrainer
EMASeq2SeqTrainer = PGDSeq2SeqTrainer


# In[ ]:


# ==========================================
# 4. Model training (fine-tuning with PGD)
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

trainer = PGDSeq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,

    # ===== PGD Settings =====
    pgd_enable=Config.PGD_ENABLE,
    pgd_steps=Config.PGD_STEPS,
    pgd_eps=Config.PGD_EPS,
    pgd_alpha=Config.PGD_ALPHA,
    pgd_attack_decoder=Config.PGD_ATTACK_DECODER,
    pgd_loss_weight=Config.PGD_LOSS_WEIGHT,
)

print(f"Starting Training with PGD (steps={Config.PGD_STEPS}, eps={Config.PGD_EPS}, alpha={Config.PGD_ALPHA}, loss_weight={Config.PGD_LOSS_WEIGHT:.4f})...")
trainer.train()


# In[ ]:


# --- Save Model ---
# Important: the model saved here will be loaded in downstream inference notebooks.
trainer.save_model(Config.OUTPUT_DIR)
tokenizer.save_pretrained(Config.OUTPUT_DIR)
print(f"Model successfully saved to {Config.OUTPUT_DIR}")

