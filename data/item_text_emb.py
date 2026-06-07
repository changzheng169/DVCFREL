import os
import html
import re
import numpy as np
from tqdm import tqdm
import gzip
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, LlamaModel
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

root_dir = r""


def parse(path):
    g = gzip.open(path, 'r')
    for l in g:
        yield eval(l)


def slice_by_batch(lst, batch_size):
    return [lst[i:i + batch_size] for i in range(0, len(lst), batch_size)]


def clean_text(raw_text):
    if isinstance(raw_text, list):
        new_raw_text = []
        for raw in raw_text:
            raw = html.unescape(raw)
            raw = re.sub(r'</?\w+[^>]*>', '', raw)
            raw = re.sub(r'["\n\r]*', '', raw)
            new_raw_text.append(raw.strip())
        cleaned_text = ' '.join(new_raw_text)
    else:
        if isinstance(raw_text, dict):
            cleaned_text = str(raw_text)[1:-1].strip()
        else:
            cleaned_text = raw_text.strip()
        cleaned_text = html.unescape(cleaned_text)
        cleaned_text = re.sub(r'</?\w+[^>]*>', '', cleaned_text)
        cleaned_text = re.sub(r'["\n\r]*', '', cleaned_text)
    index = -1
    while -index < len(cleaned_text) and cleaned_text[index] == '.':
        index -= 1
    index += 1
    if index == 0:
        cleaned_text = cleaned_text + '.'
    else:
        cleaned_text = cleaned_text[:index] + '.'
    return cleaned_text


def encode_text_feature(sentences, model_name="SFR-Embedding-Mistral", batch_size=2):
    embeddings = []
    model_path = r"{}/Rec/models/{}".format(root_dir, model_name)
    if model_name == "SFR-Embedding-Mistral":
        model = SentenceTransformer(model_path)
        for batch in tqdm(slice_by_batch(sentences, batch_size)):
            batch_emb = model.encode(batch)
            embeddings.append(batch_emb)
        embeddings = np.vstack(embeddings)
    elif model_name == "llama":
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = "left"
        tokenizer.pad_token_id = 0
        model = LlamaModel.from_pretrained(model_path, torch_dtype=torch.float32,
                                           low_cpu_mem_usage=True).to("cuda")
        with torch.no_grad():
            for batch in tqdm(slice_by_batch(sentences, batch_size)):
                encoded_sentences = tokenizer(batch, max_length=2048, truncation=False, return_tensors='pt',
                                              padding="longest").to("cuda")
                outputs = model(input_ids=encoded_sentences.input_ids, attention_mask=encoded_sentences.attention_mask)
                masked_output = outputs.last_hidden_state * encoded_sentences['attention_mask'].unsqueeze(-1)
                mean_output = masked_output.sum(dim=1) / encoded_sentences['attention_mask'].sum(dim=-1, keepdim=True)
                mean_output = mean_output.detach().cpu()
                embeddings.append(mean_output)
        embeddings = torch.cat(embeddings, dim=0).numpy()
    return embeddings


def get_text_emb(fname, model_name="SFR-Embedding-Mistral"):
    data_maps_path = r"{}/Rec/datasets/{}/datamaps.json".format(root_dir, fname)
    data_meta_path = r"{}/Rec/datasets/{}/meta.json.gz".format(root_dir, fname)
    save_path = r"{}/Rec/datasets/{}/{}_item_emb.npy".format(root_dir, fname, model_name)
    with open(data_maps_path, 'r') as f:
        data_maps = json.load(f)
    asin2id = pd.DataFrame([{"asin": k, "id": int(v)} for k, v in data_maps["item2id"].items()])
    item_data = (
        pd.DataFrame([
            meta for meta in
            parse(path=data_meta_path)
        ])
        .merge(asin2id, on="asin")
        .sort_values(by="id")
        .fillna({"brand": ""})
        .fillna({"description": ""})
        .fillna({"title": ""})
        .fillna({"price": ""})
        .fillna({"categories": ""})
    )

    sentences = item_data.apply(
        lambda row:
        "Title: " +
        str(row["title"]) + "; " +
        "Price: " +
        str(row["price"]) + "; " +
        "Categories: " +
        str(row["categories"][0] if isinstance(row["categories"], list) else row["categories"]) + "; " +
        "Brand: " +
        str(row["brand"]) + "; " +
        "Description: " +
        str(row["description"]),
        axis=1
    )
    sentences = [clean_text(sentence) for sentence in sentences.tolist()]
    item_emb = encode_text_feature(sentences, model_name=model_name)
    np.save(save_path, item_emb)
    return item_emb


if __name__ == "__main__":
    get_text_emb("beauty")
