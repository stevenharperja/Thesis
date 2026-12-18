#!/usr/bin/env python
# coding: utf-8

# # Deep Past Initiative – Machine Translation (Training Notebook)
# 
# This notebook is a **starter / baseline** for this Kaggle competition.
# 
# Main ideas:
# - Use **ByT5** to handle noisy Akkadian transliterations at the character level
# - Perform **simple sentence alignment** to increase training data
# - Fine-tune using HuggingFace `Trainer`
# 
# 
# Inference Code is [here](https://www.kaggle.com/code/takamichitoda/dpc-starter-infer).

# In[ ]:


#export as py file
# %%writefile 3-fold-train.py


# In[1]:


# get_ipython().system('pip install evaluate sacrebleu')6


# In[2]:


import os
import gc
import re
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)
from sentence_transformers import SentenceTransformer, util
import evaluate


# In[3]:


class Config:
    # Akkadian transliteration contains a lot of noise and many unknown words, so
    # ByT5, which processes text at the character (byte) level rather than the word level, is the strongest choice.
    
    notebook = "/kaggle/input/notebooks/shwesh/dpc-post-comp-generic-train"
    notebook = None

    # notebook = "./models"
    # notebook = "/kaggle/input/notebooks/shwesh/dpc-mask-fill-pretrain-2"
    # notebook = "/kaggle/input/notebooks/shwesh/dpc-mask-fill-pretrain-3-englishless"
    MODEL_NAME = None#f"{notebook}/byt5-akkadian-model/" 
    use_local_files = True
    if not notebook:
        MODEL_NAME = "google/byt5-small" 
        use_local_files = False
    
    # ByT5 tends to produce longer token sequences, but 512 tokens is enough at the sentence level.
    MAX_LENGTH = 512
    
    BATCH_SIZE = 64       # Adjust depending on GPU memory (on a P100 you can usually go with 8–16).
    EPOCHS = 4 # 4/4 
    LEARNING_RATE = 2e-4
    OUTPUT_DIR = "./scratch_models/byt5-akkadian-model"#"./new_models/byt5-akkadian-model"

n_splits = 3


# In[4]:


# Fix the seed (for reproducibility).
def seed_everything(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    
seed_everything()


# In[5]:


# INPUT_DIR = "/kaggle/input/deep-past-initiative-machine-translation"
# train_df = pd.read_csv(f"{INPUT_DIR}/train.csv")
# test_df = pd.read_csv(f"{INPUT_DIR}/test.csv")

# INPUT_DIR = "/kaggle/input/datasets/wukeneth/akkadian-v9-experi-dataset"
INPUT_DIR = "./akkadian-v9-experi-dataset"
train_df = pd.read_json(f"{INPUT_DIR}/train.json")
# test_df = pd.read_json(f"{INPUT_DIR}/eval.json") #Use this in inference.


# In[6]:


print(f"Original Train Data: {len(train_df)} docs")
print(train_df)


# In[7]:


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


# In[8]:


# # Run data augmentation.
# train_expanded = simple_sentence_aligner(train_df)
# print(f"Expanded Train Data: {len(train_expanded)} sentences (Alignment applied)")
# print(train_expanded.head())
train_expanded = train_df
#make it tiny for testing
# train_expanded = train_expanded.iloc[:100,:]


# In[9]:





# Convert to Hugging Face Dataset format & split into Train/Val.
dataset = Dataset.from_pandas(train_expanded)
# Create a validation set with test_size=0.1.
split_datasets = dataset.train_test_split(test_size=0.1, seed=42)
# After splitting, the keys are 'train' and 'test' (we'll use 'test' as validation).


# In[10]:


print(split_datasets)


# # Split for 3-fold cross validation

# In[11]:


# https://discuss.huggingface.co/t/k-fold-cross-validation/5765/5
import numpy as np
from sklearn.model_selection import KFold

from datasets import load_dataset

# First make the kfold object
folds = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# # Now make our splits based off of the labels. 
# # We can use `np.zeros()` here since it only works off of indices, we really care about the labels
# splits = folds.split(np.zeros(datasets["train"].num_rows), datasets["train"]["label"])

# # Finally, do what you want with it
# # In this case I'm overriding the train/val/test
# for train_idxs, val_idxs in splits:
    
#     datasets["test"] = datasets["validation"]
#     datasets["validation"] = datasets["train"].select(val_idxs)
#     datasets["train"] = datasets["train"].select(train_idxs)


# In[12]:


# https://stackoverflow.com/q/45115964
# print(folds)
# print(len(list(folds.split(dataset))[0][0])) #1st train
# print(len(list(folds.split(dataset))[0][1])) #1st test
# splits = folds.split(dataset)
from datasets import DatasetDict

# https://stackoverflow.com/q/45115964
# print(folds)
# print(len(list(folds.split(dataset))[0][0])) #1st train
# print(len(list(folds.split(dataset))[0][1])) #1st test
splits = iter(
    DatasetDict({
        "train": dataset.select(train_idxs),
        "test": dataset.select(val_idxs),
    })
    for train_idxs, val_idxs in folds.split(range(len(dataset)))
)


# In[13]:


splits = list(splits)
print(splits)


# In[ ]:


for i,split_datasets in enumerate(splits):
    # ##################################################DELETE THIS AFTER
    # if(i==0):
    #     print("skipping {}".format(i))
    #     continue
    ### Split
    # cur_split = next(splits)
    # split_datasets = {
    #     "train" : cur_split[0],
    #     "test" : cur_split[1]
    # }
    # split_datasets = next(splits)
    # ==========================================
    # 3. Tokenization & preprocessing
    # ==========================================
    # if(Config.use_local_files):
    #     Config.MODEL_NAME = f"{Config.notebook}/byt5-akkadian-model{i}/"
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

    # ==========================================
    # 4. Model training (fine-tuning)
    # ==========================================
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSeq2SeqLM.from_pretrained(Config.MODEL_NAME, local_files_only=Config.use_local_files)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Metric (chrF++ is part of the competition metric and measures character-level precision/overlap).
    metric = evaluate.load("chrf")
    
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple): preds = preds[0]
        try:
            decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        except:
            print(f"The bad preds are: {preds}")
            print(f"with type:{preds.__class__.__name__}")
            print("Ignoring computing metrics and continuing onward")
            return {"chrf": 0} 
        # Ignore -100 in the labels.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]
        
        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"chrf": result["score"]}
    
    args = Seq2SeqTrainingArguments(
        output_dir=Config.OUTPUT_DIR + str(i),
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
        logging_steps=10,               # Inspect logs in more detail.
        report_to="none"
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics
    )
    
    print("Starting Training (FP32 mode)...")
    trainer.train()

    # --- Save Model ---
    # Important: the model saved here will be loaded in the next notebook.
    trainer.save_model(Config.OUTPUT_DIR + str(i))
    tokenizer.save_pretrained(Config.OUTPUT_DIR + str(i))
    print(f"Model saved to {Config.OUTPUT_DIR + str(i)}")
    


# In[ ]:




