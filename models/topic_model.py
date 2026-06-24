from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

def topics(texts, n_topics=5):
    vectorizer = CountVectorizer(
        max_features=1000,
        stop_words="english",
        max_df=0.85,
        min_df=2
    )
    x = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=100
    )
    lda.fit(x)
    return vectorizer, lda, vectorizer.get_feature_names_out()
