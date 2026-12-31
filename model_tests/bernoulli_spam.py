
import numpy as np
import pandas as pd

from collections import Counter
from helpers.model_runners import real_world_model_run
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import make_pipeline

# DISCORD
# 0: Clean
# 1: Scam (Phishing/Fake Nitro/Crypto/Spam Bursts)
# 1630 Clean
# 201 Scam

df = pd.read_csv("hf://datasets/wangyuancheng/discord-phishing-scam-clean/discord-phishing-scam-detection.csv")
# print(df.head())

# Data Cleaning
df["label"] = df["label"].replace(1, "Scam")
df["label"] = df["label"].replace(0, "Clean")


# Scoring
for label in ["Clean", "Scam"]:
    messages = df.loc[df["label"] == label, "msg_content"]

    # Stop Words
    vectorizer = CountVectorizer(binary = True, stop_words = "english")
    X_words = vectorizer.fit_transform(messages)

    frequencies = X_words.sum(axis = 0).A1
    words = vectorizer.get_feature_names_out()

    word_counts = Counter(dict(zip(words, frequencies)))

    print(f"\n{label}: ")
    print(word_counts.most_common(20))

    # Count remaining words in each message
    remaining_words = np.asarray(X_words.sum(axis = 1)).flatten()

    # Identify rows with zero remaining words
    empty_rows = np.where(remaining_words == 0)[0]

    print("Empty Rows:", len(empty_rows))
    print("Empty Row Indices:", empty_rows)

    prevalence = frequencies / len(messages)

    vocabulary = vectorizer.get_feature_names_out()
    word_prevalence = dict(zip(vocabulary, prevalence))

    print(sorted(word_prevalence.items(), key = lambda x: x[1], reverse = True)[:20])

    X = vectorizer.fit_transform(df["msg_content"])

    # Vocabulary dimensionality
    n_observations, n_features = X.shape

    # Feature occurrence counts
    feature_counts = np.asarray(X.sum(axis = 0)).flatten()

    # Matrix sparsity
    total_entries = n_observations * n_features
    nonzero_entries = X.nnz
    zero_entries = total_entries - nonzero_entries

    print("\n[Dimensionality Analysis]")

    print("Observations:", n_observations)
    print("Features:", n_features)
    print("Total Possible Entries:", total_entries)

    print("Non-Zero Entries:", nonzero_entries)
    print("Zero entries:", zero_entries)

    print("Matrix Density:", nonzero_entries / total_entries)
    print("Matrix Sparsity:", zero_entries / total_entries)

    print("\n[Feature Frequency]")

    print("Features Occurring Once:", np.sum(feature_counts == 1))
    print("Features Occurring <= 5 Times:", np.sum(feature_counts <= 5))
    print("Features Occurring <= 10 Times:", np.sum(feature_counts <= 10))
    print("Features Occurring <= 20 Times:", np.sum(feature_counts <= 20))

    print(df.head())

# df.to_csv("data/real_world_datasets/discord_phishing_scam_detection.csv", index = False)

# COMPARISON 1
# Stop Word Difference
# Fit_Priors False
# 0.1 Smoothing

a_model = make_pipeline(CountVectorizer(binary = True, stop_words = "english"),
                            BernoulliNB(
                                alpha = 0.1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = False,
                                class_prior = None
                            )
                        )

results = real_world_model_run(a_model, df["msg_content"], df["label"], 0.2, 12, "Clean", "Scam")
results.to_csv("results/real_spam_results/1_stopwords_removed_discord_results.csv", index = True)

b_model = make_pipeline(CountVectorizer(binary = True),
                            BernoulliNB(
                                alpha = 0.1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = False,
                                class_prior = None
                            )
                        )

results = real_world_model_run(b_model, df["msg_content"], df["label"], 0.2, 12, "Clean", "Scam")
results.to_csv("results/real_spam_results/1_stopwords_kept_discord_results.csv", index = True)

# COMPARISON 2
# Stop Word Difference
# Fit_Priors False
# 0.1 Smoothing
# min_df = 2 for Both

a_model = make_pipeline(CountVectorizer(binary = True, stop_words = "english", min_df = 2),
                            BernoulliNB(
                                alpha = 0.1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = False,
                                class_prior = None
                            )
                        )

results = real_world_model_run(a_model, df["msg_content"], df["label"], 0.2, 12, "Clean", "Scam")
results.to_csv("results/real_spam_results/2_stopwords_removed_discord_results.csv", index = True)

b_model = make_pipeline(CountVectorizer(binary = True, min_df = 2),
                            BernoulliNB(
                                alpha = 0.1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = False,
                                class_prior = None
                            )
                        )

results = real_world_model_run(b_model, df["msg_content"], df["label"], 0.2, 12, "Clean", "Scam")
results.to_csv("results/real_spam_results/2_stopwords_kept_discord_results.csv", index = True)

# COMPARISON 3
# Stop Word Difference
# Fit_Priors False
# 1 Smoothing
# min_df = 2 for Both

a_model = make_pipeline(CountVectorizer(binary = True, stop_words = "english", min_df = 2),
                            BernoulliNB(
                                alpha = 1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = False,
                                class_prior = None
                            )
                        )

results = real_world_model_run(a_model, df["msg_content"], df["label"], 0.2, 12, "Clean", "Scam")
results.to_csv("results/real_spam_results/3_stopwords_removed_discord_results.csv", index = True)

b_model = make_pipeline(CountVectorizer(binary = True, min_df = 2),
                            BernoulliNB(
                                alpha = 1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = False,
                                class_prior = None
                            )
                        )

results = real_world_model_run(b_model, df["msg_content"], df["label"], 0.2, 12, "Clean", "Scam")
results.to_csv("results/real_spam_results/3_stopwords_kept_discord_results.csv", index = True)

# COMPARISON 4
# Stop Word Difference
# Fit_Priors True
# 0.1 Smoothing
# min_df = 2 for Both

a_model = make_pipeline(CountVectorizer(binary = True, stop_words = "english", min_df = 2),
                            BernoulliNB(
                                alpha = 0.1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = True,
                                class_prior = None
                            )
                        )

results = real_world_model_run(a_model, df["msg_content"], df["label"], 0.2, 13, "Clean", "Scam")
results.to_csv("results/real_spam_results/4_stopwords_removed_discord_results.csv", index = True)

b_model = make_pipeline(CountVectorizer(binary = True, min_df = 2),
                            BernoulliNB(
                                alpha = 0.1,
                                force_alpha = True,
                                binarize = None,
                                fit_prior = True,
                                class_prior = None
                            )
                        )

results = real_world_model_run(b_model, df["msg_content"], df["label"], 0.2, 13, "Clean", "Scam")
results.to_csv("results/real_spam_results/4_stopwords_kept_discord_results.csv", index = True)

print("Shape:", df.shape)
print(df["label"].value_counts(dropna = False))
print("Missing messages:", df["msg_content"].isna().sum())
print("Empty messages:", df["msg_content"].str.strip().eq("").sum())
print("Missing labels:", df["label"].isna().sum())
print("Duplicate rows:", df.duplicated().sum())