# Importing Criteria class
from transformers import StoppingCriteriaList

# Importing modified ProteinLLMModel class
from protein_hf import ProteinLLMModel

# Importing packages imported in predict.py
import argparse
import csv
import gc
import json
import sys
import os
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
from tqdm import tqdm

# Importing from other scripts of BioReason-Pro
# Adds path to import BioReason-Pro modules
sys.path.insert(0, '/home/jod/workspace-bioreason/BioReason-Pro')

from predict import (
    get_completed_ids, 
    _download_checkpoint, 
    _build_chat_messages, 
    read_input_tsv, 
    append_results_tsv,
    load_organism_list, 
    clean_sequence, 
    validate_organism, 
    run_interpro_stage, 
    run_gogpt_stage
)
from interpro_api import run_interproscan_online, format_interpro_output
from gogpt_api import load_predictor, predict_go_terms, format_go_output
from bioreason2.dataset.prompts.cafa5 import (
    CAFA5_REASONING_TEMPLATE,
    CAFA5_REASONING_TEMPLATE_WITH_CONTEXT,
)

# Constants from predict.py, modified to work.
# REPO_ROOT changed to point to BioReason-Pro
REPO_ROOT = Path(__file__).resolve().parent.parent / "BioReason-Pro"

HF_REPO = {
    "sft": "wanglab/bioreason-pro-sft",
    "rl": "wanglab/bioreason-pro-rl",
}
GO_OBO_PATH = str(REPO_ROOT / "bioreason2" / "dataset" / "go-basic.obo")
ORGANISM_LIST_PATH = str(REPO_ROOT / "organism_list.txt")
#STOP_TOKENS = ["<|im_end|>"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model architecture (must match training config)
MODEL_ARCH = dict(
    protein_model_name="esm3_sm_open_v1",
    protein_embedding_layer=37,
    unified_go_encoder=True,
    go_hidden_dim=512,
    go_num_gat_layers=3,
    go_num_heads=8,
    go_num_reduced_embeddings=200,
    go_embedding_dim=2560,
)

# Generation defaults. Kept in step with eval.py.
GEN_DEFAULTS = dict(
    max_new_tokens=3000,
    temperature=0.0,
    top_p=0.95,
    repetition_penalty=1.0,
    batch_size=16,
    max_length_protein=2000,
    max_model_len=8192,
    # vLLM's share only; ESM3, the GO encoder and prompt embeddings sit outside it.
    gpu_memory_utilization=0.5,
    max_num_seqs=256,
)

TSV_COLUMNS = [
    "protein_id", "organism", "sequence", "sequence_length",
    "interpro", "gogpt", "generated_response",
]

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Hook function factory for saving activations for each protein and each layer:
def saving_hook_factory(layer_idx, activations, gogpt_positions, current_batch_ids):
    def hook(module, args):
        # Uses KV cache; if it's past first forward pass, skip.
        if args[0].shape[1] == 1:
            return 
        for i, pid in enumerate(current_batch_ids):
            activations[layer_idx][pid] = args[0][i, gogpt_positions[i], :].detach().clone()
    return hook

# Hook function factory for patching activations:
def patching_hook_factory(layer_idx, activations, gogpt_positions, current_batch_ids):
    def hook(module, args):
        if args[0].shape[1] == 1:
            return
        patched = args[0].clone()
        for i, pid in enumerate(current_batch_ids):
            patched[i, gogpt_positions[i], :] = activations[layer_idx][pid]
        return (patched,) + args[1:]
    return hook

# Pre-Hook function factory for masking gogpt terms before patching
def masking_hook_factory(gogpt_positions, current_batch_ids):
    def hook(module, args):
        if args[0].shape[1] == 1:
            return
        hidden_states = args[0].clone()
        for i, pid in enumerate(current_batch_ids):
            hidden_states[i, gogpt_positions[i], :] = 0
        return (hidden_states,) + args[1:]    
    return hook


# Modification of run_bioreason_stage to allow hooking and patching.
def run_patched_bioreason_stage(
    proteins: List[Dict[str, str]],
    interpro_results: Dict[str, str],
    gogpt_results: Dict[str, str],
    args,
    # Adds patching (boolean, defines if a patching experiment is being run), 
    # activations (the object with activations to be patched; none indicates a saving run),
    # patching_layer (the layer to be patched)
) -> None:
    """Run BioReason-Pro inference and write results incrementally to output TSV."""
    print(f"\n[3/3] Running BioReason-Pro inference ({args.model_type.upper()} model)...")

    # Check what's already done
    completed = get_completed_ids(args.output) if args.resume else set()
    todo = [p for p in proteins if p["protein_id"] not in completed]

    if not todo:
        print(f"  All {len(proteins)} proteins already have predictions.")
        return

    # Download checkpoint
    ckpt_dir = _download_checkpoint(args.model_type)

    # GO embeddings: go_embedding.pt in the HF checkpoint provides the cached
    # embedding, and go_projection.pt provides the projection weights.
    # No need for the per-GO-term safetensors directory.
    precomputed_path = args.go_embeddings_path  # None unless user overrides

    print(f"  Loading model...")
    # Calling regular LLM (from protein_llm.py); not vLLM
    model = ProteinLLMModel(
        ckpt_dir=ckpt_dir,
        go_obo_path=GO_OBO_PATH,
        precomputed_embeddings_path=precomputed_path,
        max_length_protein=GEN_DEFAULTS["max_length_protein"],
        max_length_text=GEN_DEFAULTS["max_model_len"] - 200 - GEN_DEFAULTS["max_length_protein"] - 2,
        max_model_len=GEN_DEFAULTS["max_model_len"],
        #gpu_memory_utilization=GEN_DEFAULTS["gpu_memory_utilization"],
        #max_num_seqs=GEN_DEFAULTS["max_num_seqs"],
        text_model_finetune=False,
        protein_model_finetune=False,
        go_model_finetune=False,
        use_unsloth=False,
        **MODEL_ARCH,
    )
    print(f"  Model loaded. Processing {len(todo)} proteins...")

    # Defines stopping_criteria akin to the vLLM case
    stop_tokens = ["<|im_end|>", "- Hypothesized Interaction Partners"]

    stop_token_ids = [
    model.text_tokenizer.encode(s, add_special_tokens=False)
    for s in stop_tokens
    ]

    stopping_criteria = StoppingCriteriaList([
    lambda input_ids, scores: any(
        input_ids[0][-len(stop_ids):].tolist() == stop_ids
        for stop_ids in stop_token_ids
    )
    ])
    # Checks if it's a saving or patching run
    if args.saving == True and args.patching == True:
        raise ValueError("A run must be either patching or saving; cannot be both.")

    if args.saving == True:
        print("Saving Run")
        # Calls activations
        if args.activation_path == None:
            raise ValueError("--activation_path must be provided")
        if os.path.exists(args.activation_path):
            activations = torch.load(args.activation_path)
        else:
            num_layers = 36
            activations = {layer: {} for layer in range(num_layers)}

    if args.patching == True:
        if args.activation_path == None:
            raise ValueError("--activation_path must be provided")
        else:
            activations = torch.load(args.activation_path)
        print("Patching Run")

    batch_size = args.batch_size
    num_batches = (len(todo) + batch_size - 1) // batch_size

    # The process below stores the number of positions between end of prompt and end of GO speculation (since the suffix of the prompt is fixed, as per cafa5.py)
    suffix = "\n\nReason about the function of the protein and focus more on its Molecular Function, Biological Process, Cellular Component. Summarize in UniProt format.<|im_end|>\n<|im_start|>assistant\n"
    n_suffix_tokens = len(model.text_tokenizer.encode(suffix))

    for batch_idx in tqdm(range(num_batches), desc="  BioReason", unit="batch"):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(todo))
        batch = todo[start:end]

        # objects for storing protein ids and gogpt predictions
        current_batch_ids = []
        current_batch_gogpt = []

        hooks = []

        try:
            # Build prompts and inputs
            prompts = []
            sequences = []
            go_aspects = []

            for sample in batch:
                pid = sample["protein_id"]
                messages = _build_chat_messages(
                    sample["organism"],
                    interpro_results.get(pid, ""),
                    # Change: parsing arg ablate_gogpt allows ablating GO-GPT's output
                    "" if args.ablate_gogpt else gogpt_results.get(pid, ""),
                )
                prompt_string = model.text_tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                prompts.append(prompt_string)
                sequences.append(sample["sequence"])
                go_aspects.append("all")
                # Add protein_id to the current batch's protein_id object, used for tracking activations
                current_batch_ids.append(pid)
                current_batch_gogpt.append(gogpt_results.get(pid, ""))
                
            original_padding_side = model.text_tokenizer.padding_side
            model.text_tokenizer.padding_side = "left"

            processed = model.processor(
                text=prompts,
                batch_protein_sequences=[[seq] for seq in sequences],
                batch_go_aspects=go_aspects,
                max_length_text=model.max_length_text,
                max_length_protein=model.max_length_protein,
                return_tensors="pt",
            )

            model.text_tokenizer.padding_side = original_padding_side

            input_ids = processed.get("input_ids").to(DEVICE)
            attention_mask = processed.get("attention_mask").to(DEVICE)

            # Length of each prompt, padded.
            n_tokens = input_ids.shape[1]

            # Now we can calculate the gogpt positions.
            # First, where it ends
            gogpt_end = n_tokens - n_suffix_tokens

            # Then, the positions themselves, stored as slice objects
            gogpt_positions = []
            for gogpt_pred in current_batch_gogpt:
                n_gogpt_tokens = len(model.text_tokenizer.encode(gogpt_pred))
                gogpt_start = gogpt_end - n_gogpt_tokens
                # Positions, to be used in patching
                gogpt_positions.append(slice(gogpt_start, gogpt_end))

            # Attaches the hooks

            if args.saving == True:
                for idx, layer in enumerate(model.text_model.model.layers):
                    hook = layer.register_forward_pre_hook(saving_hook_factory(idx, activations, gogpt_positions, current_batch_ids))
                    hooks.append(hook)

            elif args.patching == True:
                for idx in range(args.patching_layer):
                    hook = model.text_model.model.layers[idx].register_forward_pre_hook(masking_hook_factory(gogpt_positions, current_batch_ids))
                    hooks.append(hook)
                
                hook = model.text_model.model.layers[args.patching_layer].register_forward_pre_hook(patching_hook_factory(args.patching_layer, activations, gogpt_positions, current_batch_ids))
                hooks.append(hook)

            with torch.inference_mode():
                # With huggingface, the output needs to go through tokenizer.
                # Moreover, with huggingface greedy strategy must be dealt with
                if args.temperature == 0.0:
                    outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        protein_sequences=sequences,
                        batch_idx_map=list(range(len(batch))),
                        go_aspects=go_aspects,
                        stopping_criteria=stopping_criteria,
                        structure_coords=processed.get("structure_coords"),
                        do_sample = False,
                        top_p=args.top_p,
                        max_new_tokens=args.max_new_tokens,
                        repetition_penalty=args.repetition_penalty,
                        # HF's inference doesn't use the stop argument
                        # stop=STOP_TOKENS,
                    )
                else:
                    outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        protein_sequences=sequences,
                        batch_idx_map=list(range(len(batch))),
                        go_aspects=go_aspects,
                        stopping_criteria=stopping_criteria,
                        structure_coords=processed.get("structure_coords"),
                        do_sample = True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_new_tokens=args.max_new_tokens,
                        repetition_penalty=args.repetition_penalty,
                        # HF's inference doesn't use the stop argument
                        # stop=STOP_TOKENS,
                    )
            # This gives us the desired output
            outputs = model.text_tokenizer.batch_decode(outputs, skip_special_tokens=True)

            # saves activations
            if args.saving:
                                
                torch.save(activations, args.activation_path)

            # Collect results
            batch_results = []
            for i, sample in enumerate(batch):
                response = outputs[i] if i < len(outputs) else ""
                batch_results.append({
                    "protein_id": sample["protein_id"],
                    "organism": sample["organism"],
                    "sequence": sample["sequence"],
                    "sequence_length": str(len(sample["sequence"])),
                    "interpro": interpro_results.get(sample["protein_id"], ""),
                    "gogpt": gogpt_results.get(sample["protein_id"], ""),
                    "generated_response": response,
                })

            append_results_tsv(args.output, batch_results)

        except torch.cuda.OutOfMemoryError:
            print(f"\n  OOM on batch {batch_idx}. Skipping.")
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"\n  Error on batch {batch_idx}: {e}")
            traceback.print_exc()

        finally:
            for hook in hooks:
                hook.remove()

    total = len(get_completed_ids(args.output))
    print(f"  Done. {total}/{len(proteins)} proteins have predictions.")

def run_patched_pipeline(args):
    """Run the full prediction pipeline."""
    print(f"BioReason-Pro Prediction Pipeline")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")
    print(f"  Model:  {args.model_type.upper()}")

    # Read and validate input
    proteins = read_input_tsv(args.input)
    valid_organisms = load_organism_list()

    print(f"  Loaded {len(proteins)} proteins. Validating...")
    for p in proteins:
        p["sequence"] = clean_sequence(p["sequence"])
        p["organism"] = validate_organism(p["organism"], valid_organisms)
        p["sequence_length"] = str(len(p["sequence"]))
        if not p["sequence"]:
            raise ValueError(f"Protein '{p['protein_id']}' has an empty sequence after cleaning")

    print(f"  Validation complete.")

    # Checkpoint paths (timestamped to avoid collisions across runs)
    stem = Path(args.output).stem
    out_dir = str(Path(args.output).parent) or "."
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # Change: added possibility of parsing checkpoints as args
    interpro_ckpt = args.interpro_ckpt or os.path.join(out_dir, f"{stem}_interpro_{timestamp}.json")
    gogpt_ckpt = args.gogpt_ckpt or os.path.join(out_dir, f"{stem}_gogpt_{timestamp}.json")

    # Stage 1: InterPro
    interpro_results = run_interpro_stage(proteins, interpro_ckpt, args.resume)

    # Stage 2: GO-GPT
    gogpt_results = run_gogpt_stage(proteins, gogpt_ckpt, args.resume)

    # Stage 3: BioReason-Pro
    run_patched_bioreason_stage(proteins, interpro_results, gogpt_results, args)


    print(f"\nPipeline complete. Results at: {args.output}")

def parse_args():
    parser = argparse.ArgumentParser(
        description="BioReason-Pro: Predict protein function from sequence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", required=True, help="Input TSV file (protein_id, organism, sequence)")
    parser.add_argument("--output", required=True, help="Output TSV file")
    parser.add_argument("--model_type", choices=["sft", "rl"], default="rl", help="Model type (default: rl)")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints / skip completed proteins")
    parser.add_argument("--batch_size", type=int, default=GEN_DEFAULTS["batch_size"])
    parser.add_argument("--max_new_tokens", type=int, default=GEN_DEFAULTS["max_new_tokens"])
    parser.add_argument("--temperature", type=float, default=GEN_DEFAULTS["temperature"])
    parser.add_argument("--top_p", type=float, default=GEN_DEFAULTS["top_p"])
    parser.add_argument("--repetition_penalty", type=float, default=GEN_DEFAULTS["repetition_penalty"])
    parser.add_argument("--go_embeddings_path", type=str, default=None,
                        help="Path to GO embeddings dir (optional, only if go_embedding.pt missing from checkpoint)")
    # Change: added ablate_gogpt arg.
    parser.add_argument("--ablate_gogpt", action="store_true", help="Replace GO-GPT output with an empty string")
    # Change: added args for checkpoints
    parser.add_argument("--interpro_ckpt", type = str, default = None, help = "Path to existing Interpro checkpoint")
    parser.add_argument("--gogpt_ckpt", type = str, default = None, help = "Path to existing GO-GPT checkpoint")
    # Change: added arguments for patching runs
    parser.add_argument("--patching", action="store_true", help="Pass if it is a patching run")
    parser.add_argument("--patching_layer", type = int, default = None, help="Layer to patch in the patching run")
    parser.add_argument("--saving", action="store_true", help ="Pass if it is a saving run")
    parser.add_argument("--activation_path", type = str, default = None, help="Path to activation")

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    run_patched_pipeline(args)