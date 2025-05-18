import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from tqdm import tqdm

def load_data(filepath):
    df = pd.read_csv(filepath)
    if 'type' in df.columns: df = df.drop(columns=['type'])
    if 'Is_discontinued' in df.columns:
        df = df[df.Is_discontinued == False]
        df = df.drop(columns=['Is_discontinued'])
    if 'id' in df.columns: df = df.drop(columns=['id'])
    return df

def extract_features(df):
    def get_comp(row):
        return row['short_composition1'].split('(')[0].lower().rstrip()
    def get_value(row):
        try: return row['short_composition1'].split('(')[1].lower().rstrip().rstrip(')')
        except: return ""
    df['primary_comp'] = df.apply(get_comp, axis=1)
    df['value'] = df.apply(get_value, axis=1)
    df['entire_comp'] = df['primary_comp'] + ' ' + np.where(df['short_composition2'].isna(), '', df['short_composition2'].astype(str))
    return df

def generate_embeddings(df, columns):
    embedding_models = {}
    for col in columns:
        sentences = [[value] for value in df[col].unique()]
        model = Word2Vec(sentences, min_count=1, vector_size=100)
        embedding_models[col] = model
        df[col + '_embeddings'] = df[col].apply(lambda x: model.wv[x].reshape(1, -1) if x in model.wv else [])
    return df, embedding_models
