
#Zomato Restaurant Clustering & Sentiment Analysis (Gachibowli)


import os
import re
import string
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import nltk

# ---------------- CONFIG ---------------- #

READ_CSV_META = "Zomato Restaurant names and Metadata.csv"
READ_CSV_REVIEWS = "Zomato Restaurant reviews.csv"

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Ensure NLTK basics are available
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

# ------------- 1. LOAD DATA ------------- #

print("Current working directory:", os.getcwd())
print("Files in cwd:", os.listdir())

meta = pd.read_csv(READ_CSV_META)
reviews = pd.read_csv(READ_CSV_REVIEWS)

print("\n=== META HEAD ===")
print(meta.head())
print("\n=== META INFO ===")
print(meta.info())

print("\n=== REVIEWS HEAD ===")
print(reviews.head())
print("\n=== REVIEWS INFO ===")
print(reviews.info())

# -------- 2. BASIC CLEANING (META) ------ #

# Standard column names (strip spaces)
meta.columns = [c.strip() for c in meta.columns]

# Clean Cost: remove commas, cast to numeric
if 'Cost' in meta.columns:
    meta['Cost'] = (meta['Cost']
                    .astype(str)
                    .str.replace(',', '', regex=False)
                    .str.strip())
    meta['Cost'] = pd.to_numeric(meta['Cost'], errors='coerce')
    meta['Cost'].fillna(meta['Cost'].median(), inplace=True)

# Fill text missing
for col in ['Collections', 'Cuisines', 'Timings']:
    if col in meta.columns:
        meta[col] = meta[col].fillna('Unknown')

# Number of cuisines
if 'Cuisines' in meta.columns:
    meta['num_cuisines'] = meta['Cuisines'].apply(
        lambda x: len([c for c in str(x).split(',') if c.strip()])
    )

# Flags from Collections
keywords = [
    "Hyderabad's Hottest",
    "Great Buffets",
    "Best Bars & Pubs",
    "Food Hygiene Rated Restaurants in Hyderabad",
    "Trending This Week",
    "Top-Rated"
]

for key in keywords:
    safe_name = (key.lower()
                 .replace(' ', '_')
                 .replace("'", '')
                 .replace('&', 'and'))
    meta[safe_name] = meta['Collections'].str.contains(key, case=False, na=False).astype(int)

# Time flags
if 'Timings' in meta.columns:
    meta['open_late'] = meta['Timings'].str.contains(
        '1 AM|2 AM|3 AM|4 AM|5 AM', case=False, na=False
    ).astype(int)
    meta['open_morning'] = meta['Timings'].str.contains(
        '6 AM|7 AM|8 AM', case=False, na=False
    ).astype(int)

# -------- 3. BASIC CLEANING (REVIEWS) ---- #

reviews.columns = [c.strip() for c in reviews.columns]

# Rating numeric
if 'Rating' in reviews.columns:
    reviews['Rating'] = pd.to_numeric(reviews['Rating'], errors='coerce')

# Drop rows without review or rating
reviews = reviews.dropna(subset=['Review', 'Rating'])

# Optional: parse Time
if 'Time' in reviews.columns:
    reviews['Time_dt'] = pd.to_datetime(reviews['Time'], errors='coerce')
    reviews['Review_Year'] = reviews['Time_dt'].dt.year

# Extract simple reviewer meta (number of reviews and followers)
def parse_reviewer_meta(text):
    # example: "3 Reviews , 2 Followers"
    if pd.isna(text):
        return pd.Series({'num_reviews_user': np.nan, 'num_followers_user': np.nan})
    nums = re.findall(r'(\d+)\s+Review', text)
    foll = re.findall(r'(\d+)\s+Follower', text)
    n_rev = int(nums[0]) if nums else np.nan
    n_foll = int(foll[0]) if foll else np.nan
    return pd.Series({'num_reviews_user': n_rev, 'num_followers_user': n_foll})

if 'Metadata' in reviews.columns:
    meta_parsed = reviews['Metadata'].apply(parse_reviewer_meta)
    reviews = pd.concat([reviews, meta_parsed], axis=1)

# ---------- 4. SIMPLE EDA PLOTS ---------- #

sns.set(style="whitegrid", palette="Set2")

# Rating distribution
plt.figure(figsize=(6,4))
sns.histplot(reviews['Rating'], bins=5, kde=False)
plt.title("Distribution of Review Ratings")
plt.savefig(os.path.join(PLOT_DIR, "rating_distribution.png"), bbox_inches='tight')
plt.close()

# Cost distribution
plt.figure(figsize=(6,4))
sns.histplot(meta['Cost'], bins=20, kde=True)
plt.title("Distribution of Cost for Two")
plt.savefig(os.path.join(PLOT_DIR, "cost_distribution.png"), bbox_inches='tight')
plt.close()

# Top cuisines
if 'Cuisines' in meta.columns:
    all_cuisines = (
        meta['Cuisines']
        .str.split(',')
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
    )
    plt.figure(figsize=(8,4))
    sns.barplot(x=all_cuisines.values, y=all_cuisines.index)
    plt.title("Top 10 Cuisines")
    plt.xlabel("Number of Restaurants")
    plt.savefig(os.path.join(PLOT_DIR, "top_cuisines.png"), bbox_inches='tight')
    plt.close()

print(f"Saved basic plots into folder: {PLOT_DIR}")

# ---------- 5. MERGE META + REVIEWS ------ #

# standard name join
if 'Name' in meta.columns and 'Restaurant' in reviews.columns:
    meta['Name_clean'] = meta['Name'].str.strip().str.lower()
    reviews['Restaurant_clean'] = reviews['Restaurant'].str.strip().str.lower()

    review_agg = reviews.groupby('Restaurant_clean').agg({
        'Rating': ['mean', 'count'],
        'Pictures': 'sum'
    }).reset_index()
    review_agg.columns = ['Restaurant_clean', 'avg_rating', 'num_reviews', 'total_pictures']

    meta_merged = meta.merge(review_agg, left_on='Name_clean', right_on='Restaurant_clean', how='left')
else:
    meta_merged = meta.copy()

print("\n=== MERGED META HEAD ===")
print(meta_merged.head())

# ---------- 6. TEXT PREPROCESSING -------- #

def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"\d+", " ", text)                     # digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)

print("\nCleaning review text (this may take a bit)...")
reviews['Review_clean'] = reviews['Review'].astype(str).apply(clean_text)

# ---------- 7. SENTIMENT / RATING MODEL -- #

# Make a binary label: 1 = rating >= 4 (positive), 0 = rating <= 3
reviews = reviews.dropna(subset=['Rating'])
reviews['label_positive'] = (reviews['Rating'] >= 4).astype(int)

X_text = reviews['Review_clean']
y = reviews['label_positive']

tfidf = TfidfVectorizer(max_features=5000)
X_tfidf = tfidf.fit_transform(X_text)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

log_reg = LogisticRegression(max_iter=200, n_jobs=-1)

param_grid = {
    "C": [0.1, 1, 5],
    "class_weight": [None, "balanced"]
}

grid = GridSearchCV(
    log_reg,
    param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=0
)

print("\nTraining Logistic Regression with TF-IDF...")
grid.fit(X_train, y_train)
best_lr = grid.best_estimator_
print("Best params:", grid.best_params_)

y_pred = best_lr.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n=== SENTIMENT MODEL RESULTS (Logistic Regression) ===")
print(f"Accuracy : {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall   : {rec:.3f}")
print(f"F1-score : {f1:.3f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Neg/Neutral","Positive"],
            yticklabels=["Neg/Neutral","Positive"])
plt.title("Confusion Matrix - Review Rating Classifier")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(PLOT_DIR, "confusion_matrix_logreg.png"), bbox_inches='tight')
plt.close()

# ---------- 8. RESTAURANT CLUSTERING ----- #

# Select numeric features for clustering
cluster_features = ['Cost', 'num_cuisines', 'avg_rating', 'num_reviews',
                    'open_late', 'open_morning']

cluster_features = [f for f in cluster_features if f in meta_merged.columns]

cluster_df = meta_merged.dropna(subset=cluster_features).copy()

X_clust = cluster_df[cluster_features].values
scaler = StandardScaler()
X_clust_scaled = scaler.fit_transform(X_clust)

# Try k=3 clusters (can change)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_clust_scaled)
cluster_df['cluster'] = cluster_labels

sil = silhouette_score(X_clust_scaled, cluster_labels)
print(f"\nSilhouette score for k={k}: {sil:.3f}")

# Cluster summary by cost and rating
cluster_summary = cluster_df.groupby('cluster')[['Cost', 'avg_rating', 'num_reviews']].mean()
print("\n=== Cluster Summary (mean values) ===")
print(cluster_summary)

# Scatter plot cost vs avg_rating by cluster
plt.figure(figsize=(6,4))
sns.scatterplot(x='Cost', y='avg_rating',
                hue='cluster', data=cluster_df, palette='Set2')
plt.title("Restaurant Clusters (Cost vs Avg Rating)")
plt.savefig(os.path.join(PLOT_DIR, "clusters_cost_rating.png"), bbox_inches='tight')
plt.close()

print(f"\nAll plots saved in '{PLOT_DIR}' folder. Script finished.")
