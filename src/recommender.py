import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class PharmaRecommender:
    def __init__(self, weights=None):
        self.weights = weights if weights else {
            'price(₹)': 0.5,
            'manufacturer_name_embeddings': 0.3,
            'primary_comp_embeddings': 0.8,
            'entire_comp_embeddings': 1.0,
            'value_embeddings': 0.8
        }

    def _calculate_cosine(self, vec1, vec2):
        v1 = np.array(vec1).reshape(1, -1)
        v2 = np.array(vec2).reshape(1, -1)
        return cosine_similarity(v1, v2)[0][0]

    def get_recommendations(self, target_medicine, dataset, top_n=5):
        def calculate_score(row):
            scores = []
            for col, weight in self.weights.items():
                if col not in dataset.columns: continue
                sim = self._calculate_cosine(target_medicine[col].values[0], row[col])
                scores.append(sim * weight)
            return sum(scores)
        result_df = dataset.copy()
        result_df['similarity_score'] = result_df.apply(calculate_score, axis=1)
        return result_df.nlargest(top_n + 1, 'similarity_score')[1:]
