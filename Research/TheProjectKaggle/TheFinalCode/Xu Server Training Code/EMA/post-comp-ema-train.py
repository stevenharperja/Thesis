#!/usr/bin/env python
# coding: utf-8

# # Deep Past Initiative – Machine Translation (Training Notebook with EMA)
# 
# This notebook fine-tunes **ByT5** with **Exponential Moving Average (EMA)** for the Kaggle Deep Past competition.
# 
# Main ideas:
# - Use **ByT5** to handle noisy Akkadian transliterations at the character level
# - Perform sentence-level training
# - Fine-tune using HuggingFace `Seq2SeqTrainer` enhanced with **ModelEMA** (parameter shadow weights)
# - Dual evaluation: track both raw model and EMA model validation metrics (chrF)
# - Automatically export final and epoch checkpoint weights with EMA applied for inference

# In[ ]:





# In[ ]:





# In[1]:


# get_ipython().system('pip install evaluate sacrebleu')


# In[2]:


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


# In[3]:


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

    # ===== EMA Settings (referenced from dpc-t5-train) =====
    EMA_ENABLE = True
    EMA_DECAY = 0.999              # EMA decay rate (0.999 ~ 0.9999)
    EMA_START_STEP = 0             # Optimizer update step to begin maintaining EMA
    EMA_UPDATE_EVERY = 1           # Update frequency (every N optimizer steps)
    EMA_FP32 = True                # Store EMA shadow weights in FP32
    EMA_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # "cpu" / "cuda" (use "cpu" if GPU VRAM is tight)
    EMA_USE_FOR_EVAL = False        # Evaluate EMA model on validation set alongside base model
    EMA_USE_FOR_SAVE = True        # Save checkpoint with EMA shadow weights


# In[4]:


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
# # 3.5. Model EMA & EMASeq2SeqTrainer
# # =====================================================================
# # Exponential Moving Average (EMA) maintains shadow weights across training steps
# # to smooth out parameter updates and produce a more stable, generalized model.

# In[ ]:


# =====================================================================
# Model EMA & EMASeq2SeqTrainer (EMA Only)
# =====================================================================

class ModelEMA:
    """
    Exponential Moving Average of model parameters.
    Shadow weights are stored on `device` (cpu/cuda) and optionally in fp32.
    """
    def __init__(
        self,
        model,
        decay: float = 0.9999,
        device: Optional[str] = "cpu",
        use_fp32: bool = True,
        update_every: int = 1,
    ):
        self.decay = float(decay)
        self.device = device          # "cpu" / "cuda" / None
        self.use_fp32 = bool(use_fp32)
        self.update_every = int(update_every)

        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self.num_updates: int = 0

        self._register(model)

    def _get_store_dtype(self, p: torch.Tensor) -> torch.dtype:
        if self.use_fp32 and p.dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        return p.dtype

    def _resolve_device(self) -> Optional[str]:
        if self.device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return self.device

    def _register(self, model):
        base = model.module if hasattr(model, "module") else model
        target_device = self._resolve_device()
        for name, p in base.named_parameters():
            if (not p.requires_grad) or (not torch.is_floating_point(p.data)):
                continue
            dtype = self._get_store_dtype(p.data)
            t = p.detach()
            if target_device is not None:
                t = t.to(device=target_device, dtype=dtype)
            else:
                t = t.to(dtype=dtype)
            self.shadow[name] = t.clone()

    @torch.no_grad()
    def update(self, model):
        # Call AFTER optimizer step
        self.num_updates += 1
        if (self.update_every > 1) and (self.num_updates % self.update_every != 0):
            return

        base = model.module if hasattr(model, "module") else model
        for name, p in base.named_parameters():
            if name not in self.shadow:
                continue
            if not torch.is_floating_point(p.data):
                continue

            src = p.detach()
            if self.device is not None:
                src = src.to(device=self.shadow[name].device, dtype=self.shadow[name].dtype)
            else:
                src = src.to(dtype=self.shadow[name].dtype)

            self.shadow[name].mul_(self.decay).add_(src, alpha=(1.0 - self.decay))

    @torch.no_grad()
    def store(self, model):
        self.backup = {}
        base = model.module if hasattr(model, "module") else model
        for name, p in base.named_parameters():
            if name in self.shadow:
                self.backup[name] = p.detach().clone()

    @torch.no_grad()
    def copy_to(self, model):
        base = model.module if hasattr(model, "module") else model
        for name, p in base.named_parameters():
            if name not in self.shadow:
                continue
            v = self.shadow[name].to(device=p.device, dtype=p.dtype)
            p.data.copy_(v)

    @torch.no_grad()
    def restore(self, model):
        if not self.backup:
            return
        base = model.module if hasattr(model, "module") else model
        for name, p in base.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}

    @contextlib.contextmanager
    def apply_and_restore(self, model):
        self.store(model)
        self.copy_to(model)
        try:
            yield
        finally:
            self.restore(model)


# --- EMA-Enhanced Seq2SeqTrainer ---
class EMASeq2SeqTrainer(Seq2SeqTrainer):
    def __init__(
        self,
        *args,
        # ===== EMA =====
        ema_enable: bool = True,
        ema_decay: float = 0.999,
        ema_start_step: int = 0,
        ema_update_every: int = 1,
        ema_fp32: bool = True,
        ema_device: Optional[str] = "cuda" if torch.cuda.is_available() else "cpu",
        ema_use_for_eval: bool = True,
        ema_use_for_save: bool = True,
        **kwargs
    ):
        # Handle tokenizer / processing_class cross-version compatibility
        tok = kwargs.pop("processing_class", None) or kwargs.pop("tokenizer", None)
        try:
            super().__init__(*args, processing_class=tok, **kwargs)
        except TypeError:
            super().__init__(*args, tokenizer=tok, **kwargs)

        self.ema_enable = bool(ema_enable)
        self.ema_decay = float(ema_decay)
        self.ema_start_step = int(ema_start_step)
        self.ema_update_every = int(ema_update_every)
        self.ema_fp32 = bool(ema_fp32)
        self.ema_device = ema_device
        self.ema_use_for_eval = bool(ema_use_for_eval)
        self.ema_use_for_save = bool(ema_use_for_save)
        self.ema: Optional[ModelEMA] = None

        self._last_train_inputs_for_log = None
        self._ema_last_global_step = -1

    def is_world_process_zero(self) -> bool:
        if hasattr(super(), "is_world_process_zero"):
            return super().is_world_process_zero()
        rank = int(os.environ.get("RANK", "-1"))
        return rank in (-1, 0)

    def _ema_target(self):
        m = getattr(self, "deepspeed", None)
        if m is None:
            m = getattr(self, "model_wrapped", None)
        if m is None:
            m = self.model
        return m

    def _maybe_init_ema(self):
        if (not self.ema_enable) or (self.ema is not None):
            return

        gs = int(getattr(self.state, "global_step", 0))
        if gs < self.ema_start_step:
            return

        self.ema = ModelEMA(
            self._ema_target(),
            decay=self.ema_decay,
            device=self.ema_device,
            use_fp32=self.ema_fp32,
            update_every=self.ema_update_every,
        )
        if self.is_world_process_zero():
            print(f"[EMA] Initialized at global_step={gs} (decay={self.ema_decay}, device={self.ema_device})")

    def _maybe_log_save_evaluate(self, *args, **kwargs):
        if self.ema_enable:
            self._maybe_init_ema()

            if self.ema is not None:
                gs = int(getattr(self.state, "global_step", 0))
                if gs != self._ema_last_global_step:
                    if not getattr(self, "optimizer_step_was_skipped", False):
                        self.ema.update(self._ema_target())
                    self._ema_last_global_step = gs

        return super()._maybe_log_save_evaluate(*args, **kwargs)

    def _compute_plain_loss_no_grad(self, model, inputs) -> float:
        if inputs is None:
            return float("nan")
        was_training = model.training
        model.eval()
        with torch.no_grad():
            loss = Seq2SeqTrainer.compute_loss(self, model, inputs, return_outputs=False)
            if self.args.n_gpu > 1 and hasattr(loss, "mean"):
                loss = loss.mean()
            loss_val = float(loss.detach().float().cpu().item())
        model.train(was_training)
        return loss_val

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.is_world_process_zero():
            self._last_train_inputs_for_log = dict(inputs)

        if num_items_in_batch is not None:
            try:
                return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                return super().training_step(model, inputs)
        return super().training_step(model, inputs)

    def _run_eval_loop(self, dataloader, description: str, metric_key_prefix: str, ignore_keys=None):
        prediction_loss_only = (self.compute_metrics is None) and (not self.args.predict_with_generate)

        if hasattr(self, "evaluation_loop"):
            return self.evaluation_loop(
                dataloader,
                description=description,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        else:
            return self.prediction_loop(
                dataloader,
                description=description,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )

    def _dbg_ema_delta(self, keys):
        if (not self.is_world_process_zero()) or (self.ema is None):
            return
        base = self._ema_target()
        m = base.module if hasattr(base, "module") else base

        for k in keys:
            if k not in self.ema.shadow:
                continue
            p = dict(m.named_parameters()).get(k, None)
            if p is None:
                continue

            shadow = self.ema.shadow[k]
            cur = p.detach().to(device=shadow.device, dtype=shadow.dtype)

            diff = (shadow - cur)
            mad = diff.abs().mean().item()
            mx  = diff.abs().max().item()
            rel = (diff.float().norm() / (cur.float().norm() + 1e-12)).item()
            print(f"[DBG EMA] {k}: mean|d|={mad:.3e}, max|d|={mx:.3e}, relL2={rel:.3e}")

    def _set_gen_kwargs_from_args(self):
        gen_kwargs = {}
        if getattr(self.args, "generation_max_length", None) is not None:
            gen_kwargs["max_length"] = self.args.generation_max_length
        if getattr(self.args, "generation_num_beams", None) is not None:
            gen_kwargs["num_beams"] = self.args.generation_num_beams
        self.gather_function = getattr(self.accelerator, "gather", None)
        self._gen_kwargs = gen_kwargs

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval", **gen_kwargs):
        if gen_kwargs:
            self._gen_kwargs = gen_kwargs
        else:
            self._set_gen_kwargs_from_args()

        base = self.model.module if hasattr(self.model, "module") else self.model
        old_cache = getattr(base.config, "use_cache", True)
        base.config.use_cache = True
        try:
            if self.is_world_process_zero() and self.ema is not None:
                print(f"\n[EMA] Status: num_updates={self.ema.num_updates}")
                self._dbg_ema_delta([
                    "shared.weight",
                    "encoder.block.0.layer.0.SelfAttention.q.weight",
                    "decoder.block.0.layer.0.SelfAttention.q.weight",
                ])

            # ===== 1) Standard Model Eval =====
            eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
            eval_dataloader = self.get_eval_dataloader(eval_dataset)

            start_time = time.time()
            output = self._run_eval_loop(
                eval_dataloader, "Evaluation", metric_key_prefix, ignore_keys=ignore_keys
            )
            metrics = dict(output.metrics)
            metrics.update(speed_metrics(metric_key_prefix, start_time, output.num_samples))

            # ===== 2) EMA Model Eval =====
            if self.ema_enable and self.ema_use_for_eval:
                self._maybe_init_ema()
                if self.ema is not None:
                    eval_dataloader_ema = self.get_eval_dataloader(eval_dataset)
                    if gen_kwargs:
                        self._gen_kwargs = gen_kwargs
                    else:
                        self._set_gen_kwargs_from_args()
                    with self.ema.apply_and_restore(self._ema_target()):
                        start_time_ema = time.time()
                        ema_output = self._run_eval_loop(
                            eval_dataloader_ema, "EMA Evaluation", "ema_eval", ignore_keys=ignore_keys
                        )
                        ema_metrics = dict(ema_output.metrics)
                        ema_metrics.update(speed_metrics("ema_eval", start_time_ema, ema_output.num_samples))
                    metrics.update(ema_metrics)

            # ===== 3) Log & Callback =====
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        finally:
            base.config.use_cache = old_cache
        return metrics

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        if (not self.ema_enable) or (not self.ema_use_for_save):
            return super().save_model(output_dir=output_dir, _internal_call=_internal_call)

        self._maybe_init_ema()
        if self.ema is None:
            return super().save_model(output_dir=output_dir, _internal_call=_internal_call)

        if self.is_world_process_zero():
            print(f"[EMA] Applying shadow weights before saving model to {output_dir or self.args.output_dir}...")
        with self.ema.apply_and_restore(self._ema_target()):
            return super().save_model(output_dir=output_dir, _internal_call=_internal_call)

    def log(self, logs, *args, **kwargs):
        if self.ema_enable and self.is_world_process_zero() and ("loss" in logs):
            self._maybe_init_ema()

            if self._last_train_inputs_for_log is not None:
                target = self._ema_target()
                try:
                    train_batch_loss = self._compute_plain_loss_no_grad(target, self._last_train_inputs_for_log)
                    logs["train_loss"] = train_batch_loss

                    if self.ema is not None:
                        with self.ema.apply_and_restore(target):
                            ema_train_batch_loss = self._compute_plain_loss_no_grad(target, self._last_train_inputs_for_log)
                        logs["ema_train_loss"] = ema_train_batch_loss
                except Exception:
                    pass

        return super().log(logs, *args, **kwargs)

# Backward-compatible alias
AdvSeq2SeqTrainer = EMASeq2SeqTrainer


# In[ ]:


# ==========================================
# 4. Model training (fine-tuning with EMA)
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

trainer = EMASeq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,

    # ===== EMA Settings =====
    ema_enable=Config.EMA_ENABLE,
    ema_decay=Config.EMA_DECAY,
    ema_start_step=Config.EMA_START_STEP,
    ema_update_every=Config.EMA_UPDATE_EVERY,
    ema_fp32=Config.EMA_FP32,
    ema_device=Config.EMA_DEVICE,
    ema_use_for_eval=Config.EMA_USE_FOR_EVAL,
    ema_use_for_save=Config.EMA_USE_FOR_SAVE,
)

print(f"Starting Training with Model EMA (decay={Config.EMA_DECAY}, device={Config.EMA_DEVICE})...")
trainer.train()


# In[ ]:


# --- Save Model ---
# Important: the model saved here will be loaded in downstream inference notebooks.
# EMASeq2SeqTrainer automatically applies EMA shadow weights before saving when ema_use_for_save=True.
trainer.save_model(Config.OUTPUT_DIR)
tokenizer.save_pretrained(Config.OUTPUT_DIR)
print(f"Model successfully saved with EMA weights to {Config.OUTPUT_DIR}")

