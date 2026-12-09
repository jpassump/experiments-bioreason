# Evaluates the output of BioReason-Pro in respect to the GO term predictions.
import pandas as pd
import re
from datasets import load_dataset
import argparse
import ast
from goatools.obo_parser import GODag
import os


godag = GODag(os.path.expanduser('~/workspace-bioreason/BioReason-Pro/gogpt/data/go-basic.obo'))

# Function to propagate go terms up the dag
def propagate(go_terms, godag):
    propagated = set(go_terms)
    for term in go_terms:
        if term in godag:
            propagated.update(godag[term].get_all_parents())
    return list(propagated)

# First: calculating weighted F-Max:
# Function that calculates Precision for one aspect
def precision(df, df_test):
    
    df = df.merge(df_test, how = 'left', on = 'protein_id').dropna(subset = 'go').reset_index(drop = True)
    df['go'] = df['go'].apply(ast.literal_eval)
    
    df['preds'] = df['preds'].apply(lambda x: propagate(x, godag))
    df['go'] = df['go'].apply(lambda x: propagate(x, godag))

    TP = 0
    FP = 0

    for i in range(df.shape[0]):
        for pred in df.loc[i, 'preds']:
            if pred in df.loc[i, 'go']:
                TP += 1
            else:
                FP += 1

    if TP + FP == 0:
        prec = 0
    else:
        prec = TP/(TP + FP)
    
    return prec

def recall(df, df_test):

    df = df.merge(df_test, how = 'left', on = 'protein_id').dropna(subset = 'go').reset_index(drop = True)
    df['go'] = df['go'].apply(ast.literal_eval)

    df['preds'] = df['preds'].apply(lambda x: propagate(x, godag))
    df['go'] = df['go'].apply(lambda x: propagate(x, godag))

    TP = 0
    FN = 0

    for i in range(df.shape[0]):
        for pred in df.loc[i, 'preds']:
            if pred in df.loc[i, 'go']:
                TP += 1
        for go in df.loc[i, 'go']:
            if go not in df.loc[i, 'preds']:
                FN += 1

    if TP + FN == 0:
        rec = 0
    else:
        rec = TP/(TP + FN)
    
    return rec

# Function that calculates F1 for one aspect
def metrics(df, df_test):
    # Receives a dataset df with protein_id and a preds column and a dataset df_test with protein_id and a go column
    # Returns the weighted F-Max result
    prec = precision(df, df_test)
    rec = recall(df, df_test)
    n = df_test.dropna(subset = 'go').shape[0]
    
    if prec == 0 and rec == 0:
        f1 = 0
    else:
        f1 = 2 * prec * rec / (prec + rec)

    return(prec, rec, f1, n)

# Function that calculates weighted F-max
def weighted_fmax(df, df_test):
    prec_mf, rec_mf, f1_mf, n_mf = metrics(df.select('protein_id', 'preds_mf').rename({'preds_mf':'preds'}, axis = 1), df_test.select('protein_id', 'go_mf').rename({'go_mf':'go'}, axis = 1))
    prec_bp, rec_bp, f1_bp, n_bp = metrics(df.select('protein_id', 'preds_bp').rename({'preds_bp':'preds'}, axis = 1), df_test.select('protein_id', 'go_bp').rename({'go_bp':'go'}, axis = 1))
    prec_cc, rec_cc, f1_cc, n_cc = metrics(df.select('protein_id', 'preds_cc').rename({'preds_cc':'preds'}, axis = 1), df_test.select('protein_id', 'go_cc').rename({'go_cc':'go'}, axis = 1))

    wprec = (prec_mf * n_mf + prec_bp * n_bp + prec_cc * n_cc)/(n_mf + n_bp + n_cc)
    wrec = (rec_mf * n_mf + rec_bp * n_bp + rec_cc * n_cc)/(n_mf + n_bp + n_cc) 
    fmax = (f1_mf * n_mf + f1_bp * n_bp + f1_cc * n_cc)/(n_mf + n_bp + n_cc)


    return(wprec, wrec, fmax)


# Second: dataset with each protein, the ground-truth GO terms, and the predicted GO terms.
# Function that handles the format mismatch between BioReason-Pro outputs (aux function for output_formatting)
def aux_formatting(text, aspect):
    ASPECTS = ["Molecular Function", "Biological Process", "Cellular Component"]
    idx = ASPECTS.index(aspect)

    next_aspect = ASPECTS[idx + 1] if idx < len(ASPECTS) - 1 else ''

    # In the first format, returns Aspect:\n- GO:\d{7} name-of-go\n- GO:\d{7} name-of-go...
    if f"{aspect}:\n" in text:
        match = re.search(rf'{aspect}(?s:.)*{next_aspect}', text)
        if match:
            text = match.group(0)
            text = re.sub(rf'{aspect}\n-\s((?s:.)*)-\s{next_aspect}', r'\1', text).split('\n- ')
        else:
            text = ''
    # In the second format, returns Aspect: GO:\d{7}\nAspect: GO:\d{7}...
    else:
        text = re.findall(rf'{aspect}:\sGO:\d{{7}}', text)
    
    # Now that the object is a list of GO terms and their names, we find only the GO terms themselves.
    text = " ".join(text)
    go_terms = re.findall(r'GO:\d{7}', text)
    return(go_terms)

# Function that takes output from BioReason-Pro and turns it into a better format.
def output_formatting(df):
    # We only need protein_id and the response
    df = df.loc[:, ['protein_id', 'generated_response']]
    df['generated_response'] = df['generated_response'].apply(lambda x: re.sub(r'<think>(?s:.)*</think>', r'', x))

    # Format response to obtain GO terms for each aspect.
    df['preds_mf'] = df['generated_response'].apply(lambda x: aux_formatting(x, 'Molecular Function'))
    df['preds_bp'] = df['generated_response'].apply(lambda x: aux_formatting(x, 'Biological Process'))
    df['preds_cc'] = df['generated_response'].apply(lambda x: aux_formatting(x, 'Cellular Component'))

    # The output still has GO terms "packed"; this is by design, to be unpacked during the metrics part.

    return(df.drop('generated_response', axis = 1))

parser = argparse.ArgumentParser(description = "Evaluate predictions from BioReason-Pro")
parser.add_argument('--input', type = str, required = True, help = "Path to the results of BioReason-Pro")
parser.add_argument('--output', type = str, required = True, help = "Path to results tsv")
parser.add_argument('--patching_layer', type = int, help = "Layer of patching; not passing is equivalent of saving run")

if __name__ == "__main__":
    args = parser.parse_args()
    df = pd.read_csv(args.input, sep = '\t')
    df = output_formatting(df)
    df_test = load_dataset("wanglab/bioreason-pro-test-data", split = 'test').select_columns(['protein_id', 'go_bp', 'go_mf', 'go_cc']).to_pandas()
    
    wprec, wrec, fmax = weighted_fmax(df, df_test)

    results = pd.DataFrame([{'layer':args.patching_layer, 
    'precision':wprec, 
    'recall':wrec,
    'fmax':fmax}])

    if os.path.exists(args.output):
        results.to_csv(args.output, sep='\t', mode='a', header=False, index=False)
    else:
        results.to_csv(args.output, sep='\t', mode='w', header=True, index=False)

    print(f"Precision: {wprec:.4f}")
    print(f"Recall: {wrec:.4f}")
    print(f"F-Max: {fmax:.4f}")
    

# Empirical results: 
# With GO-GPT: 0.584
# Without GO-GPT: 0.196