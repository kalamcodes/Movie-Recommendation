# ==========================================================
# MOVIE RECOMMENDATION USING K-MEANS CLUSTERING
# STREAMLIT WEB APPLICATION
# ==========================================================

# ==========================================================
# IMPORT LIBRARIES
# ==========================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)
st.markdown(
    '<div class="subtitle">👨‍💻 Developed by KALAM KHAN</div>',
    unsafe_allow_html=True
)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>

    .main .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-left: 4rem;
        padding-right: 4rem;
        padding-bottom: 3rem;
    }

    .main h1 {
        font-size: 46px;
    }

    .main h2 {
        font-size: 30px;
    }

    .main h3 {
        font-size: 24px;
    }

    .main .stButton > button {
        min-height: 45px;
        font-size: 16px;
    }

    .main .stSelectbox label {
        font-size: 16px;
        font-weight: 600;
    }

    .main [data-testid="stMetricValue"] {
        font-size: 28px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

@st.cache_resource
def load_model():

    kmeans = joblib.load(
        "kmeans_model.pkl"
    )

    scaler = joblib.load(
        "scaler.pkl"
    )

    pca = joblib.load(
        "pca_model.pkl"
    )

    return kmeans, scaler, pca


# ==========================================================
# LOAD CLUSTERED DATASET
# ==========================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        "clustered_movies_dataset.csv"
    )


# ==========================================================
# LOAD TRAINING INFORMATION
# ==========================================================

@st.cache_resource
def load_training_information():

    wcss = joblib.load(
        "wcss.pkl"
    )

    centers = joblib.load(
        "cluster_centers.pkl"
    )

    centroids_pca = joblib.load(
        "centroids_pca.pkl"
    )

    return (
        wcss,
        centers,
        centroids_pca
    )


# ==========================================================
# LOAD FILES
# ==========================================================

try:

    kmeans, scaler, pca = load_model()

    df = load_dataset()

    (
        wcss,
        centers,
        centroids_pca
    ) = load_training_information()

except FileNotFoundError as e:

    st.error(
        f"Required file not found: {e}"
    )

    st.info(
        "Please run train_model.py first."
    )

    st.stop()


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


# ==========================================================
# REQUIRED COLUMNS CHECK
# ==========================================================

required_columns = [
    "UserID",
    "Age",
    "Action",
    "Comedy",
    "Drama",
    "Horror",
    "Romance",
    "SciFi",
    "Cluster"
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    st.error(
        "The clustered dataset is missing "
        f"these columns: {missing_columns}"
    )

    st.info(
        "Run train_model.py again to create "
        "clustered_movies_dataset.csv."
    )

    st.stop()


# ==========================================================
# CLUSTER NAMES
# ==========================================================

def generate_cluster_names(centers):

    names = {}

    for cluster in range(
        len(centers)
    ):

        center = centers.iloc[
            cluster
        ]

        top_features = (
            center[features]
            .sort_values(
                ascending=False
            )
            .head(2)
            .index
            .tolist()
        )

        first = top_features[0]
        second = top_features[1]

        if {first, second} == {
            "Action",
            "SciFi"
        }:

            name = (
                "Action & Sci-Fi Enthusiasts"
            )

        elif {first, second} == {
            "Comedy",
            "Romance"
        }:

            name = (
                "Comedy & Romance Lovers"
            )

        elif {first, second} == {
            "Drama",
            "Romance"
        }:

            name = (
                "Drama & Romance Lovers"
            )

        elif {first, second} == {
            "Action",
            "Horror"
        }:

            name = (
                "Action & Horror Fans"
            )

        elif {first, second} == {
            "Comedy",
            "Drama"
        }:

            name = (
                "Comedy & Drama Lovers"
            )

        elif {first, second} == {
            "Drama",
            "SciFi"
        }:

            name = (
                "Drama & Sci-Fi Fans"
            )

        elif {first, second} == {
            "Horror",
            "SciFi"
        }:

            name = (
                "Horror & Sci-Fi Fans"
            )

        else:

            name = (
                f"{first} & {second} Fans"
            )

        names[cluster] = name

    return names


cluster_names = generate_cluster_names(
    centers
)


# ==========================================================
# SESSION STATE INITIALIZATION
# ==========================================================

user_ids = df["UserID"].tolist()


if "selected_user" not in st.session_state:

    st.session_state[
        "selected_user"
    ] = user_ids[0]


if "show_result" not in st.session_state:

    st.session_state[
        "show_result"
    ] = False


# ==========================================================
# CALLBACK FUNCTIONS
# ==========================================================

def use_sample_user():

    sample_user = df.sample(
        n=1,
        random_state=42
    )

    st.session_state[
        "selected_user"
    ] = int(
        sample_user.iloc[0]["UserID"]
    )

    st.session_state[
        "show_result"
    ] = False


def reset_user():

    st.session_state[
        "selected_user"
    ] = user_ids[0]

    st.session_state[
        "show_result"
    ] = False


def find_similar_users():

    st.session_state[
        "show_result"
    ] = True


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title(
        "🎬 Movie Recommendation"
    )

    st.markdown("---")

    st.subheader(
        "Project Information"
    )

    st.write(
        """
        This application uses the
        K-Means Clustering algorithm
        to group users according to
        their movie genre preferences.
        """
    )

    st.markdown("---")

    st.write(
        "**Algorithm:** K-Means Clustering"
    )

    st.write(
        f"**Clusters:** {kmeans.n_clusters}"
    )

    st.write(
        f"**Dataset:** {len(df):,} Users"
    )

    st.write(
        "**Features:** 6 Movie Genres"
    )

    st.write(
        "**Scaling:** StandardScaler"
    )

    st.markdown("---")

    st.subheader(
        "Features Used"
    )

    for feature in features:

        st.write(
            f"• {feature}"
        )

    st.markdown("---")

    st.subheader(
        "User Clusters"
    )

    for cluster in sorted(
        cluster_names
    ):

        st.write(
            f"• {cluster_names[cluster]}"
        )

    st.markdown("---")

    st.write(
        "**Developer:** Danish Solkar"
    )


# ==========================================================
# MAIN TITLE
# ==========================================================

st.markdown(
    """
    <h1 style="
        text-align:center;
        font-size:46px;
        margin-top:10px;
        margin-bottom:5px;
    ">
        🎬 Movie Recommendation
    </h1>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <p style="
        text-align:center;
        color:#777;
        font-size:20px;
        margin-bottom:35px;
    ">
        Movie Recommendation using K-Means Clustering
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# PROJECT DESCRIPTION
# ==========================================================

st.info(
    """
    Select a User ID to identify the user's movie
    preference cluster and find other users with
    similar movie preferences.
    """
)


# ==========================================================
# SAMPLE USER
# ==========================================================

st.markdown("---")

st.header(
    "🧪 Try a Sample User"
)


sample_col1, sample_col2, sample_col3 = st.columns(
    [2, 4, 2]
)


with sample_col2:

    st.button(
        "📋 Use Sample User",
        width="stretch",
        on_click=use_sample_user
    )


# ==========================================================
# USER INFORMATION
# ==========================================================

st.markdown("---")

st.header(
    "👤 User Information"
)


input_col1, input_col2 = st.columns(
    2,
    gap="large"
)


# ==========================================================
# USER ID
# ==========================================================

with input_col1:

    user_id = st.selectbox(
        "👤 Select User ID",
        options=user_ids,
        key="selected_user"
    )


# ==========================================================
# GET SELECTED USER
# ==========================================================

selected_user_data = df[
    df["UserID"] == user_id
]


if selected_user_data.empty:

    st.error(
        "User ID not found."
    )

    st.stop()


selected_user_data = (
    selected_user_data.iloc[0]
)


# ==========================================================
# DISPLAY ACTUAL AGE
# ==========================================================

with input_col2:

    st.metric(
        "Age",
        int(
            selected_user_data["Age"]
        )
    )


# ==========================================================
# USER PREFERENCE PREVIEW
# ==========================================================

st.markdown("---")

st.subheader(
    "🎬 Selected User's Preferences"
)


preference_col1, preference_col2, preference_col3 = st.columns(
    3
)


for index, feature in enumerate(
    features
):

    column = [
        preference_col1,
        preference_col2,
        preference_col3
    ][index % 3]

    with column:

        st.metric(
            feature,
            f"{selected_user_data[feature]:.0f}/10"
        )


# ==========================================================
# BUTTONS
# ==========================================================

st.markdown("---")


button_col1, button_col2, button_col3 = st.columns(
    [2, 4, 2]
)


with button_col2:

    st.button(
        "🔍 Find Similar Users",
        width="stretch",
        on_click=find_similar_users
    )


# ==========================================================
# RESET BUTTON
# ==========================================================

reset_col1, reset_col2, reset_col3 = st.columns(
    [3, 2, 3]
)


with reset_col2:

    st.button(
        "🔄 Reset",
        width="stretch",
        on_click=reset_user
    )


# ==========================================================
# RECOMMENDATION RESULT
# ==========================================================

if st.session_state["show_result"]:

    # ------------------------------------------------------
    # SELECTED USER CLUSTER
    # ------------------------------------------------------

    predicted_cluster = int(
        selected_user_data[
            "Cluster"
        ]
    )


    cluster_name = cluster_names[
        predicted_cluster
    ]


    # ------------------------------------------------------
    # USER FEATURES
    # ------------------------------------------------------

    user_features = pd.DataFrame(
        [
            [
                selected_user_data[
                    feature
                ]
                for feature in features
            ]
        ],
        columns=features
    )


    # ------------------------------------------------------
    # SCALE SELECTED USER
    # ------------------------------------------------------

    user_scaled = scaler.transform(
        user_features
    )


    # ------------------------------------------------------
    # SCALE ALL USERS
    # ------------------------------------------------------

    dataset_features = df[
        features
    ]


    dataset_scaled = scaler.transform(
        dataset_features
    )


    # ------------------------------------------------------
    # CALCULATE EUCLIDEAN DISTANCE
    # ------------------------------------------------------

    distances = (
        (
            dataset_scaled -
            user_scaled
        ) ** 2
    ).sum(
        axis=1
    ) ** 0.5


    recommendation_df = (
        df.copy()
    )


    recommendation_df[
        "Distance"
    ] = distances


    # ------------------------------------------------------
    # FIND USERS FROM SAME CLUSTER
    # ------------------------------------------------------

    similar_users = (
        recommendation_df[
            (
                recommendation_df[
                    "Cluster"
                ] == predicted_cluster
            )
            &
            (
                recommendation_df[
                    "UserID"
                ] != user_id
            )
        ]
        .sort_values(
            "Distance"
        )
        .head(5)
    )


    # ------------------------------------------------------
    # CALCULATE SIMILARITY
    # ------------------------------------------------------

    if len(
        similar_users
    ) > 0:

        max_distance = (
            similar_users[
                "Distance"
            ].max()
        )


        if max_distance > 0:

            similar_users[
                "Similarity"
            ] = (
                1 -
                (
                    similar_users[
                        "Distance"
                    ] /
                    max_distance
                )
            ) * 100

        else:

            similar_users[
                "Similarity"
            ] = 100.0


    # ======================================================
    # RECOMMENDATION RESULT
    # ======================================================

    st.markdown("---")

    st.header(
        "📊 Recommendation Result"
    )


    st.success(
        f"✅ User {user_id} belongs to "
        f"**{cluster_name}**"
    )


    # ======================================================
    # USER DETAILS
    # ======================================================

    st.subheader(
        "📌 User Details"
    )


    detail_col1, detail_col2, detail_col3 = st.columns(
        3
    )


    with detail_col1:

        st.metric(
            "User ID",
            int(user_id)
        )


    with detail_col2:

        st.metric(
            "Age",
            int(
                selected_user_data[
                    "Age"
                ]
            )
        )


    with detail_col3:

        st.metric(
            "Cluster",
            predicted_cluster
        )


    # ======================================================
    # CLUSTER PROFILE
    # ======================================================

    st.markdown("---")

    st.subheader(
        "🎯 Cluster Profile"
    )


    centroid = centers.iloc[
        predicted_cluster
    ]


    centroid_display = pd.DataFrame(
        {
            "Genre": features,

            "Cluster Average": [
                round(
                    centroid[feature],
                    2
                )
                for feature in features
            ]
        }
    )


    st.dataframe(
        centroid_display,
        width="stretch",
        hide_index=True
    )


    st.info(
        f"""
        **Cluster Profile:** {cluster_name}

        The cluster centre represents the average
        movie preference of users belonging to
        Cluster {predicted_cluster}.
        """
    )


    # ======================================================
    # SIMILAR USERS
    # ======================================================

    st.markdown("---")

    st.subheader(
        "👥 Similar Users"
    )


    if len(
        similar_users
    ) > 0:

        recommendation_columns = [
            "UserID",
            "Age",
            "Action",
            "Comedy",
            "Drama",
            "Horror",
            "Romance",
            "SciFi",
            "Distance",
            "Similarity"
        ]


        recommendation_display = (
            similar_users[
                recommendation_columns
            ].copy()
        )


        recommendation_display[
            "Distance"
        ] = (
            recommendation_display[
                "Distance"
            ].round(3)
        )


        recommendation_display[
            "Similarity"
        ] = (
            recommendation_display[
                "Similarity"
            ].round(2)
            .astype(str)
            + "%"
        )


        st.dataframe(
            recommendation_display,
            width="stretch",
            hide_index=True
        )


    else:

        st.warning(
            "No other users were found "
            "in the same cluster."
        )


# ==========================================================
# ELBOW METHOD
# ==========================================================

st.markdown("---")

st.header(
    "📈 Elbow Method"
)


st.write(
    """
    The Elbow Method helps identify a suitable
    number of clusters by analyzing the
    Within-Cluster Sum of Squares (WCSS).
    """
)


chart_left, chart_center, chart_right = st.columns(
    [1, 3, 1]
)


with chart_center:

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )


    ax.plot(
        range(
            1,
            len(wcss) + 1
        ),
        wcss,
        marker="o",
        linewidth=2
    )


    ax.set_xlabel(
        "Number of Clusters"
    )


    ax.set_ylabel(
        "WCSS"
    )


    ax.set_title(
        "Elbow Method"
    )


    ax.grid(
        True
    )


    st.pyplot(
        fig,
        width="stretch"
    )


    plt.close(fig)


# ==========================================================
# PCA TRANSFORMATION
# ==========================================================

X_pca = pca.transform(
    scaler.transform(
        df[features]
    )
)


# ==========================================================
# USER CLUSTERS
# ==========================================================

st.markdown("---")

st.header(
    "📊 Movie User Clusters"
)


st.write(
    """
    PCA reduces the six movie preference
    features into two dimensions so that
    the user clusters can be visualized.
    """
)


chart_left, chart_center, chart_right = st.columns(
    [1, 3, 1]
)


with chart_center:

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )


    ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=df["Cluster"],
        cmap="viridis",
        s=45
    )


    ax.set_title(
        "Movie User Clusters"
    )


    ax.set_xlabel(
        "Principal Component 1"
    )


    ax.set_ylabel(
        "Principal Component 2"
    )


    ax.grid(
        True
    )


    st.pyplot(
        fig,
        width="stretch"
    )


    plt.close(fig)


# ==========================================================
# CLUSTERS WITH CENTROIDS
# ==========================================================

st.markdown("---")

st.header(
    "🎯 Movie User Clusters with Centroids"
)


st.write(
    """
    The X markers represent the K-Means
    cluster centroids.
    """
)


chart_left, chart_center, chart_right = st.columns(
    [1, 3, 1]
)


with chart_center:

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )


    ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=df["Cluster"],
        cmap="viridis",
        s=45,
        label="Users"
    )


    ax.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        c="red",
        s=300,
        label="Centroids"
    )


    ax.set_title(
        "Movie User Clusters with Centroids"
    )


    ax.set_xlabel(
        "Principal Component 1"
    )


    ax.set_ylabel(
        "Principal Component 2"
    )


    ax.legend()

    ax.grid(
        True
    )


    st.pyplot(
        fig,
        width="stretch"
    )


    plt.close(fig)


# ==========================================================
# CLUSTER SUMMARY
# ==========================================================

st.markdown("---")

st.header(
    "📋 Movie Cluster Summary"
)


summary = []


for cluster in sorted(
    cluster_names
):

    cluster_count = int(
        (
            df["Cluster"] ==
            cluster
        ).sum()
    )


    row = {

        "Cluster":
            cluster,

        "Cluster Profile":
            cluster_names[
                cluster
            ],

        "Users":
            cluster_count
    }


    for feature in features:

        row[
            feature
        ] = round(
            centers.iloc[
                cluster
            ][feature],
            2
        )


    summary.append(
        row
    )


summary_df = pd.DataFrame(
    summary
)


st.dataframe(
    summary_df,
    width="stretch",
    hide_index=True
)


# ==========================================================
# DATASET PREVIEW
# ==========================================================

with st.expander(
    "📂 View Dataset"
):

    st.write(
        "First 10 records from the clustered dataset:"
    )


    st.dataframe(
        df.head(10),
        width="stretch",
        hide_index=True
    )


# ==========================================================
# DATASET INFORMATION
# ==========================================================

with st.expander(
    "📋 Dataset Information"
):

    dataset_col1, dataset_col2, dataset_col3 = st.columns(
        3
    )


    with dataset_col1:

        st.metric(
            "Total Records",
            f"{len(df):,}"
        )


    with dataset_col2:

        st.metric(
            "Total Columns",
            len(df.columns)
        )


    with dataset_col3:

        st.metric(
            "Missing Values",
            int(
                df.isnull()
                .sum()
                .sum()
            )
        )


    if (
        df.isnull()
        .sum()
        .sum()
        == 0
    ):

        st.success(
            "Dataset check passed: "
            "no missing values found."
        )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")


footer_col1, footer_col2, footer_col3 = st.columns(
    [2, 3, 2]
)


with footer_col2:

    st.markdown(
        "### 🎬 Movie Recommendation"
    )

    st.caption(
        "Machine Learning using K-Means Clustering"
    )

    st.caption(
        "Built with Streamlit"
    )

    st.caption(
        "Developed by Danish Solkar"
    )