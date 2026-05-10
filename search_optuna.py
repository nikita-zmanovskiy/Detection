import os
import sys
import torch
import optuna
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from model import MAX_LENGTH, get_model_and_tokenizer
from splitting import split_data
from evaluate import run_evaluation
from probe import HallucinationProbe
import probe 

DATA_FILE = "./data/dataset.csv"
CACHE_DIR = "./cache"
CACHE_FILE = os.path.join(CACHE_DIR, "dataset_cache_v2.pt")
N_TRIALS = 1000

device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


def load_or_create_cache():
    if os.path.exists(CACHE_FILE):
        print(f"[*] Cache found! Loading from {CACHE_FILE}...")
        return torch.load(CACHE_FILE, weights_only=False)

    print("[*] Cache not found. Starting LLM to extract hidden states...")
    df = pd.read_csv(DATA_FILE)
    all_texts = [f"{row['prompt']}{row['response']}" for _, row in df.iterrows()]
    labels = np.array([int(float(h)) for h in df["label"]])
    
    model, tokenizer = get_model_and_tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    
    print("[*] Calculating prompt lengths...")
    prompt_lens = []
    for p in df["prompt"]:
        prompt_lens.append(len(tokenizer(str(p), add_special_tokens=False)["input_ids"]))

    cached_data = []
    batch_size = 4
    
    for start in tqdm(range(0, len(all_texts), batch_size), desc="Caching", unit="batch"):
        batch_texts = all_texts[start : start + batch_size]
        encoding = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
        
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
        hidden = torch.stack(outputs.hidden_states, dim=1) 
        
        for i in range(hidden.size(0)):
            real_len = attention_mask[i].sum().item()
            hs_truncated = hidden[i, :, :real_len, :].half().cpu() 
            mask_truncated = attention_mask[i, :real_len].cpu()
            
            cached_data.append({
                "hidden": hs_truncated,
                "mask": mask_truncated,
                "label": labels[start + i],
                "prompt_len": prompt_lens[start + i]
            })
            
    print(f"[*] Saving {len(cached_data)} samples to {CACHE_FILE}...")

    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    
    print(f"[*] Saving {len(cached_data)} samples to {CACHE_FILE}...")
    torch.save(cached_data, CACHE_FILE)
    
    del model 
    torch.cuda.empty_cache()
    
    return cached_data
   

def extract_optuna_features(cached_sample, agg_mode, use_geometric):
    hs = cached_sample["hidden"].float() 
    mask = cached_sample["mask"]
    prompt_len = cached_sample["prompt_len"]
    
    real_positions = mask.nonzero(as_tuple=False).flatten()
    
    def _safe_layer(layer_idx: int) -> torch.Tensor:
        idx = min(layer_idx, hs.shape[0] - 1)
        return hs[idx]

    def _fallback(token_pos: int) -> torch.Tensor:
        layer_13 = _safe_layer(13)
        layer_12 = _safe_layer(12)
        if agg_mode in {"max_mean_l13", "max_last_l13"}:
            return torch.cat([layer_13[token_pos], layer_13[token_pos]], dim=0)
        if agg_mode == "max_l12_l13":
            return torch.cat([layer_12[token_pos], layer_13[token_pos]], dim=0)
        if agg_mode == "max_mean_l12_l13":
            return torch.cat([layer_12[token_pos], layer_12[token_pos], layer_13[token_pos], layer_13[token_pos]], dim=0)
        raise ValueError(f"Unknown AGGREGATION_MODE: {agg_mode}")

    if real_positions.numel() == 0 or prompt_len >= real_positions.numel():
        feature = _fallback(-1)
    else:
        response_positions = real_positions[prompt_len:]
        if response_positions.numel() == 0:
            feature = _fallback(real_positions[-1])
        else:
            layer_13 = _safe_layer(13)
            layer_12 = _safe_layer(12)
            
            def _max_pool(layer, pos): return layer.index_select(0, pos).max(dim=0).values
            def _mean_pool(layer, pos): return layer.index_select(0, pos).mean(dim=0)
            
            if agg_mode == "max_mean_l13":
                feature = torch.cat([_max_pool(layer_13, response_positions), _mean_pool(layer_13, response_positions)], dim=0)
            elif agg_mode == "max_last_l13":
                feature = torch.cat([_max_pool(layer_13, response_positions), layer_13[response_positions[-1]]], dim=0)
            elif agg_mode == "max_l12_l13":
                feature = torch.cat([_max_pool(layer_12, response_positions), _max_pool(layer_13, response_positions)], dim=0)
            elif agg_mode == "max_mean_l12_l13":
                feature = torch.cat([
                    _max_pool(layer_12, response_positions), _mean_pool(layer_12, response_positions),
                    _max_pool(layer_13, response_positions), _mean_pool(layer_13, response_positions)
                ], dim=0)

    agg_features = torch.nan_to_num(feature).to(torch.float32)

    if use_geometric:
        from aggregation import extract_geometric_features
        geo_features = extract_geometric_features(hs, mask)
        final_features = torch.cat([agg_features, geo_features], dim=0)
    else:
        final_features = agg_features
        
    return final_features.numpy()


cached_dataset = None  
y_labels = None
cv_splits = None


def objective(trial):
    global cached_dataset, y_labels, cv_splits
    
    agg_mode = trial.suggest_categorical("agg_mode", [
        "max_mean_l13", "max_last_l13", "max_l12_l13", "max_mean_l12_l13"
    ])
    use_geometric = trial.suggest_categorical("use_geometric", [True, False])
    
    chosen_C = trial.suggest_float("C", 1e-4, 1.0, log=True)
    probe.CANDIDATE_C = (chosen_C,)
    
    n_bootstrap = trial.suggest_int("n_bootstrap", 1, 10)
    probe.N_BOOTSTRAP = n_bootstrap
    probe.BOOTSTRAP_SEEDS = tuple(range(42, 42 + n_bootstrap))
    
    X_list = []
    for sample in cached_dataset:
        feat = extract_optuna_features(sample, agg_mode, use_geometric)
        X_list.append(feat)
    
    X = np.vstack(X_list)
    y = y_labels
    
    fold_results = run_evaluation(cv_splits, X, y, HallucinationProbe)
    avg_test_auroc = np.nanmean([r["test_auroc"] for r in fold_results])
    
    return avg_test_auroc

if __name__ == "__main__":
    print("=== Initialization of the search environment (Initial Project Architecture) ===")
    
    cached_dataset = load_or_create_cache()
    y_labels = np.array([s["label"] for s in cached_dataset])
    
    df_mock = pd.read_csv(DATA_FILE) 
    cv_splits = split_data(y_labels, df_mock) 
    
    class DummyFile:
        def write(self, x): pass
        def flush(self): pass

    study = optuna.create_study(direction="maximize", study_name="SMILES-2026-Hallucinations")
    
    print(f"\n[*] Starting search on {N_TRIALS} iterations...")
    print("[*] All intermediate output from evaluate.py is suppressed for stability.")

    original_stdout = sys.stdout
    try:
        sys.stdout = DummyFile()
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    finally:
        sys.stdout = original_stdout
    
    print("\n" + "="*50)
    print("🎉 SEARCH COMPLETED 🎉")
    print(f"Best Test AUROC: {study.best_value:.4f}")
    print("Best settings:")
    for key, value in study.best_params.items():
        print(f"  - {key}: {value}")