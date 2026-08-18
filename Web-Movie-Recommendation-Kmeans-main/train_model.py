# ==========================================================
# MOVIE RECOMMENDATION USING K-MEANS CLUSTERING
# MODEL TRAINING
# ==========================================================

# Import Libraries

import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv("movies_dataset.csv")

print("Dataset Loaded Successfully!")

print("\nFirst 5 Records:\n")
print(df.head())

print("\nTotal Records:", len(df))


# ==========================================================
# FEATURES
# ==========================================================

features = [
    "Action",
    "Comedy",
    "Drama",
    "Horror",
    "Romance",
    "SciFi"
]

X = df[features]


# ==========================================================
# STANDARDIZATION
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================================
# ELBOW METHOD
# ==========================================================

wcss = []

for i in range(1, 8):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)


print("\nWCSS Values:")

for i, value in enumerate(wcss, start=1):

    print(
        f"Clusters {i}: {value:.2f}"
    )


# ==========================================================
# TRAIN K-MEANS MODEL
# ==========================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(
    X_scaled
)


print("\nK-Means Model Trained Successfully!")


# ==========================================================
# CLUSTER CENTRES
# ==========================================================

centers = scaler.inverse_transform(
    kmeans.cluster_centers_
)

centers = pd.DataFrame(
    centers,
    columns=features
)


print("\nCluster Centres:")

for i in range(len(centers)):

    print(f"\nCluster {i}")

    print(
        f"Action   : {centers.loc[i, 'Action']:.2f}"
    )

    print(
        f"Comedy   : {centers.loc[i, 'Comedy']:.2f}"
    )

    print(
        f"Drama    : {centers.loc[i, 'Drama']:.2f}"
    )

    print(
        f"Horror   : {centers.loc[i, 'Horror']:.2f}"
    )

    print(
        f"Romance  : {centers.loc[i, 'Romance']:.2f}"
    )

    print(
        f"SciFi    : {centers.loc[i, 'SciFi']:.2f}"
    )


# ==========================================================
# PCA
# ==========================================================

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(
    X_scaled
)

centroids_pca = pca.transform(
    kmeans.cluster_centers_
)


# ==========================================================
# ADD PCA VALUES TO DATASET
# ==========================================================

df["PCA1"] = X_pca[:, 0]

df["PCA2"] = X_pca[:, 1]


# ==========================================================
# SAVE TRAINED MODEL
# ==========================================================

joblib.dump(
    kmeans,
    "kmeans_model.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)

joblib.dump(
    pca,
    "pca_model.pkl"
)

joblib.dump(
    wcss,
    "wcss.pkl"
)

joblib.dump(
    centers,
    "cluster_centers.pkl"
)

joblib.dump(
    centroids_pca,
    "centroids_pca.pkl"
)


# ==========================================================
# SAVE CLUSTERED DATASET
# ==========================================================

df.to_csv(
    "clustered_movies_dataset.csv",
    index=False
)


# ==========================================================
# CLUSTER DISTRIBUTION
# ==========================================================

print("\nCluster Distribution:\n")

print(
    df["Cluster"]
    .value_counts()
    .sort_index()
)


# ==========================================================
# TRAINING COMPLETE
# ==========================================================

print("\n" + "=" * 55)

print(
    "MODEL TRAINING COMPLETED SUCCESSFULLY"
)

print("=" * 55)

print("\nFiles Created:")

print("1. kmeans_model.pkl")
print("2. scaler.pkl")
print("3. pca_model.pkl")
print("4. wcss.pkl")
print("5. cluster_centers.pkl")
print("6. centroids_pca.pkl")
print("7. clustered_movies_dataset.csv")

print("\nTotal Users:", len(df))

print(
    "Number of Clusters:",
    kmeans.n_clusters
)

print(
    "Number of Features:",
    len(features)
)

print("\nTraining completed successfully!")