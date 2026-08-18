# 🎬 Movie Preference Recommendation Using K-Means

A machine learning application that groups users according to their movie-genre preferences. The project uses K-Means Clustering to identify users with similar interests and provides a Streamlit interface for exploring user profiles and finding similar viewers.

## 📌 Project Overview

This project analyzes user preferences for different movie genres, including:

- Action
- Comedy
- Drama
- Horror
- Romance
- Sci-Fi

The genre preference values are processed and standardized before applying the K-Means algorithm. Users with similar preference patterns are assigned to the same cluster.

The application does not directly recommend a particular movie title. Instead, it identifies users with similar movie tastes and displays them as similar-user recommendations.

PCA is also used to represent the six genre features in two dimensions so that the clusters can be visualized more easily. PCA performs dimensionality reduction by projecting data into a lower-dimensional space. [46]

## 🔄 How the Application Works

The project follows this workflow:

1. The movie-preference dataset is loaded.
2. The required genre columns are selected.
3. The selected features are standardized using `StandardScaler`.
4. WCSS values are calculated for multiple cluster counts.
5. The Elbow Method is used to study a suitable value of `K`.
6. A K-Means model is trained using three clusters.
7. Every user is assigned to a cluster.
8. Cluster centers are converted back into the original feature scale.
9. PCA transforms the genre features into two principal components.
10. The Streamlit application displays the selected user's profile.
11. Other users from the same cluster are compared using Euclidean distance.
12. The closest users are shown as similar-user recommendations.

`StandardScaler` standardizes each feature using its mean and standard deviation, helping distance-based methods work on comparable feature scales. [47]

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- K-Means Clustering
- StandardScaler
- PCA
- Matplotlib
- Joblib
- Streamlit

## ✨ Main Features

- Analyze user preferences across multiple movie genres.
- Group users with similar tastes.
- Use the Elbow Method to inspect possible cluster counts.
- Display the assigned cluster for a selected user.
- Show the user's age and genre preferences.
- Compare users using Euclidean distance.
- Display the five closest users from the same cluster.
- Calculate a similarity percentage.
- Show cluster centers and average genre preferences.
- Display PCA-based cluster visualizations.
- Preview the original and clustered datasets.
- Reset the selected user through the Streamlit interface.
- Load previously trained machine learning files.

## 📁 Project Structure

```text
Movies-Recommendation-KMeans/
│
├── app.py
├── train_model.py
├── movies_dataset.csv
├── clustered_movies_dataset.csv
├── kmeans_model.pkl
├── scaler.pkl
├── pca_model.pkl
├── wcss.pkl
├── cluster_centers.pkl
├── centroids_pca.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

The listed filenames should be adjusted if your actual project contains different names.

## 📊 Dataset Details

The dataset stores user information and their preferences for different movie genres.

| Column | Description |
|---|---|
| `UserID` | Unique identification number assigned to a user |
| `Age` | Age of the user |
| `Action` | Preference score for Action movies |
| `Comedy` | Preference score for Comedy movies |
| `Drama` | Preference score for Drama movies |
| `Horror` | Preference score for Horror movies |
| `Romance` | Preference score for Romance movies |
| `SciFi` | Preference score for Science-Fiction movies |
| `Cluster` | Cluster assigned by the K-Means model |

The `Cluster` column is generated after the model assigns users to groups.

## 🧠 Machine Learning Algorithm

### K-Means Clustering

K-Means is an unsupervised learning algorithm that divides observations into a selected number of groups.

Its general process is:

1. Select the number of clusters.
2. Initialize the cluster centers.
3. Assign every user to the nearest center.
4. Calculate updated cluster centers.
5. Repeat the assignment and update steps.
6. Stop when the centers become stable.

The model used in this project is configured as follows:

```python
KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)
```

The model divides users into three groups according to their standardized movie-genre preferences. K-Means uses centroids and distance calculations to form the groups. [51]

## 📐 Elbow Method

The Elbow Method is used to examine different values of `K`.

In this project, WCSS is calculated for cluster counts from 1 through 7. WCSS represents the total squared distance between users and the centroids of their assigned clusters.

The value of `K` near the visible bend in the WCSS graph can be considered a possible cluster count. This method provides guidance, while the final choice should also depend on the dataset and the purpose of the analysis.

## 📏 Feature Scaling

The six genre-preference columns are scaled with:

```python
StandardScaler()
```

Scaling is important because K-Means compares distances between observations. Without scaling, a feature with a larger numerical range could influence the clustering more strongly than the other features.

## 📉 PCA Visualization

The project uses PCA to convert the six genre-preference columns into two principal components:

```python
PCA(n_components=2)
```

The two components are used only for visualization. They make it easier to display users and cluster centers on a two-dimensional chart.

The application can display:

- User clusters after PCA transformation.
- Cluster centers after PCA transformation.

## 👥 Similar-User Recommendation Process

The recommendation feature works in the following way:

1. A user selects a `UserID`.
2. The application retrieves the selected user's record.
3. The user's cluster is identified.
4. The genre preferences are transformed using the saved scaler.
5. The selected user is compared with other users in the same cluster.
6. Euclidean distance is calculated for each comparison.
7. The selected user is removed from the possible results.
8. Users are sorted from smallest to largest distance.
9. The five closest users are displayed.
10. A similarity percentage is shown for the recommended users.

This feature recommends similar viewers rather than selecting a specific movie title.

## 🖥️ Streamlit Application

The web interface includes:

- Movie preference dashboard.
- User ID selection.
- User age and profile information.
- Genre-preference display.
- Assigned cluster information.
- Similar-user recommendations.
- Similarity scores.
- Elbow Method chart.
- PCA cluster visualization.
- Cluster-centroid visualization.
- Cluster summary.
- Dataset preview.
- Reset option.
- Sample user option.

## 🧩 Machine Learning Workflow

```text
Load Dataset
      ↓
Select Genre Features
      ↓
Scale the Features
      ↓
Calculate WCSS
      ↓
Review the Elbow Plot
      ↓
Train K-Means
      ↓
Assign User Clusters
      ↓
Calculate Cluster Centers
      ↓
Apply PCA
      ↓
Visualize the Clusters
      ↓
Select a User
      ↓
Find the User's Cluster
      ↓
Calculate Distances
      ↓
Display Similar Users
```

## ⚙️ Installation and Setup

### 1. Open the Project Folder

```bash
cd Movies-Recommendation-KMeans
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

### 4. Install the Dependencies

```bash
python -m pip install -r requirements.txt
```

## ▶️ Run the Project

First train the model if the saved model files are not present:

```bash
python train_model.py
```

Then launch the Streamlit application:

```bash
python -m streamlit run app.py
```

The local application address displayed in the terminal can be opened in a web browser.

## 📦 Saved Model Files

| File | Purpose |
|---|---|
| `kmeans_model.pkl` | Stores the trained K-Means model |
| `scaler.pkl` | Stores the fitted feature scaler |
| `pca_model.pkl` | Stores the PCA transformation model |
| `wcss.pkl` | Stores WCSS values for the Elbow Method |
| `cluster_centers.pkl` | Stores cluster centers in the original feature scale |
| `centroids_pca.pkl` | Stores PCA-transformed cluster centers |

These files allow the Streamlit app to reuse the trained components without training the model every time.

## 💡 Example Scenario

Suppose a user has high preference scores for Action and Sci-Fi movies. The K-Means algorithm may assign the user to a cluster containing other users with similar preferences.

The application then compares the selected user's standardized preference values with other users in that cluster and displays the closest matches.

```text
Selected User
      ↓
Read Genre Preferences
      ↓
Find Assigned Cluster
      ↓
Compare with Same-Cluster Users
      ↓
Calculate Euclidean Distance
      ↓
Sort Similarity Results
      ↓
Display Top Five Users
```

## 🎯 Project Objectives

The main objectives of this project are:

- Understand unsupervised machine learning.
- Apply K-Means to preference data.
- Group users according to movie interests.
- Use feature scaling before distance-based clustering.
- Study WCSS through the Elbow Method.
- Use PCA for visual representation.
- Calculate similarity between users.
- Build an interactive Streamlit application.
- Save and load trained machine learning objects.

## 📚 Learning Outcomes

This project provided practical experience with:

- K-Means Clustering.
- User segmentation.
- Cluster centers.
- Elbow Method.
- WCSS.
- StandardScaler.
- Euclidean distance.
- PCA.
- Dimensionality reduction.
- Cluster visualization.
- Similarity-based recommendations.
- Joblib model persistence.
- Streamlit application development.

## 🔮 Future Improvements

Possible future improvements include:

- Adding actual movie names and genres.
- Recommending specific movies instead of similar users.
- Including movie ratings and watch history.
- Using collaborative filtering.
- Comparing Euclidean distance with cosine similarity.
- Allowing users to enter their own genre preferences.
- Adding interactive Plotly charts.
- Comparing K-Means with other clustering algorithms.
- Adding additional behavioral features.
- Deploying the application online.

## 👨‍💻 Author

**Kalam Khan**

Machine Learning and Python Project