import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from aggregation import aggregation_and_feature_extraction
from evaluate import print_summary, run_evaluation, save_predictions, save_results
from model import MAX_LENGTH, get_model_and_tokenizer
from probe import HallucinationProbe
from splitting import split_data

DATA_FILE = "./data/dataset.csv"   
OUTPUT_FILE = "results.json"         
BATCH_SIZE = 4
USE_GEOMETRIC = True                 
TEST_FILE = "./data/test.csv"  
PREDICTIONS_FILE = "predictions.csv" 

assert OUTPUT_FILE == "results.json"
assert PREDICTIONS_FILE == "predictions.csv"

if __name__=='__main__':
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Device       : {device}")
    print(f"Data         : {DATA_FILE}")
    print(f"Max length   : {MAX_LENGTH} tokens")
    print(f"Geometric feats: {USE_GEOMETRIC}")


    df = pd.read_csv(DATA_FILE)
    all_texts  = [f"{row['prompt']}{row['response']}" for _, row in df.iterrows()]
    all_labels = np.array([int(float(h)) for h in df["label"]])

    n_total = len(all_labels)
    print(f"Loaded {n_total} samples  "
        f"({all_labels.sum()} hallucinated / {(all_labels == 0).sum()} truthful)")
    
    print(f"Columns : {df.columns.tolist()}")
    print(f"Rows    : {len(df)}")
    print(f"Labels  : {dict(df['label'].value_counts().sort_index())}")
    print()
    row0 = df.iloc[0]
    print("── prompt (first 500 chars) " + "─" * 34)
    print(row0["prompt"][:500])
    print()
    print("── response (first 300 chars) " + "─" * 31)
    print(row0["response"][:300])
    print()
    label_str = "hallucinated" if int(row0["label"]) else "truthful"
    print(f"── label : {int(row0['label'])}  ({label_str})")
    model, tokenizer = get_model_and_tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)

    all_features: list = []
    t0 = time.time()

    for start in tqdm(range(0, len(all_texts), BATCH_SIZE),
                    desc="Extracting & aggregating", unit="batch"):

        batch_texts = all_texts[start : start + BATCH_SIZE]
        encoding = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        input_ids      = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        hidden = torch.stack(outputs.hidden_states, dim=1).float()
        mask   = attention_mask.cpu()
        for i in range(hidden.size(0)):
            feat = aggregation_and_feature_extraction(
                hidden[i],   
                mask[i],
                use_geometric=USE_GEOMETRIC,
            )
            all_features.append(feat.cpu())

    extract_time = time.time() - t0
    print(f"Done in {extract_time:.1f} s  —  {len(all_features)} feature vectors extracted")

    X = np.vstack([f.numpy() for f in all_features])  
    y = all_labels                             

    print(f"Feature matrix : {X.shape}  (feature_dim = {X.shape[1]})")
    print(f"Geometric feats: {USE_GEOMETRIC}")

    splits = split_data(y, df)

    print(f"Splits : {len(splits)} fold(s)")
    for i, (tr, va, te) in enumerate(splits):
        print(f"  Fold {i + 1}: train={len(tr)}  "
            f"val={len(va) if va is not None else 'N/A'}  test={len(te)}")

    fold_results = run_evaluation(splits, X, y, HallucinationProbe)
    
    print_summary(fold_results, X.shape[1], len(X), extract_time)
    save_results(fold_results, X.shape[1], len(X), extract_time, OUTPUT_FILE)

    df_test    = pd.read_csv(TEST_FILE)
    test_texts = [f"{row['prompt']}{row['response']}" for _, row in df_test.iterrows()]
    test_ids   = df_test.index
    print(f"Test set loaded: {len(test_texts)} samples")

    test_features: list = []

    for start in tqdm(range(0, len(test_texts), BATCH_SIZE),
                    desc="Test extraction & aggregation", unit="batch"):

        batch_texts = test_texts[start : start + BATCH_SIZE]
        encoding = tokenizer(batch_texts,return_tensors="pt",padding=True,truncation=True,max_length=MAX_LENGTH,)
        input_ids      = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        hidden = torch.stack(outputs.hidden_states, dim=1).float()
        mask   = attention_mask.cpu()

        for i in range(hidden.size(0)):
            feat = aggregation_and_feature_extraction(
                hidden[i], mask[i], use_geometric=USE_GEOMETRIC,
            )
            test_features.append(feat.cpu())

    X_test = np.vstack([f.numpy() for f in test_features]) 
    idx_non_test = np.unique(np.concatenate([np.concatenate([idx_tr, idx_va]) if idx_va is not None else idx_tr for idx_tr, idx_va, _ in splits ]))
    final_probe = HallucinationProbe()
    final_probe.fit(X[idx_non_test], y[idx_non_test])
    save_predictions(final_probe, X_test, test_ids, PREDICTIONS_FILE)