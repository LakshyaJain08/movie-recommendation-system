🎬 Movie Recommendation System

A complete end-to-end movie recommendation system built using collaborative filtering and deep learning techniques.
The project demonstrates data processing, exploratory analysis, recommender algorithms, hyperparameter optimization, evaluation metrics, and an interactive demo system.

This system recommends movies to users based on their watch history and ratings, similar to how platforms like Netflix or Amazon Prime suggest content.

🚀 Project Objective:

The goal of this project is to build a scalable recommendation engine that can:

-Recommend movies for existing users based on historical ratings.

-Handle cold-start users by allowing them to input their favorite movies.

-Predict user preferences using collaborative filtering models.

-Evaluate recommendations using industry-standard ranking metrics.

🧠 Recommender System Architecture

The system follows this pipeline:
Raw Dataset
│
▼
Data Parsing & Preprocessing
│
▼
Exploratory Data Analysis
│
▼
Feature Preparation
│
▼
Model Training
├── Matrix Factorization (SVD)
└── Neural Collaborative Filtering
│
▼
Model Evaluation
│
▼
Interactive Recommendation Demo

📂 Project Structure
movie-recommendation-system/
│
├── data/
│   ├── raw/
│   │   ├── movie_titles_1_.csv
│   │   └── ratings.txt
│   │
│   ├── processed/
│   │   ├── movies.parquet
│   │   ├── ratings.parquet
│   │   └── merged.parquet
│
├── notebooks/
│   ├── 01_data_parsing.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_svd_experiments.ipynb
│   └── 04_ncf_experiments.ipynb
│
├── src/
│   ├── config/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   ├── api/
│   └── utils/
│
├── models/
│   ├── svd_model.pkl
│   ├── ncf_model.pth
│   ├── user_encoder.pkl
│   └── movie_encoder.pkl
│
├── demo/
│   └── run_demo.py
│
├── requirements.txt
├── Dockerfile
└── README.md

📊 Dataset

This project uses the Netflix Prize Dataset, which contains:

Feature	Description
Users	~480,000
Movies	~17,000
Ratings	~100 million
Rating scale	1–5

Dataset files:
ratings.txt
movie_titles.csv

This project uses the Netflix Prize Dataset.

Due to GitHub size limitations, the dataset is not included in this repository.

You can download it from:

Netflix Prize Dataset

https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data

or

https://www.kaggle.com/netflix-inc/netflix-prize-data

After downloading, users should place the files inside:

data/raw/

Final folder structure should look like:

data/
└── raw/
    ├── movie_titles_1_.csv
    └── ratings.txt


🔎 Exploratory Data Analysis

Key analyses performed:

-User Activity Distribution
-Shows how frequently users rate movies.
-Movie Popularity Distribution
-Identifies highly rated and frequently watched movies.

-Rating Distribution
-Most ratings are between 3 and 5, indicating positive bias.

-User-Movie Interaction Matrix
-Visualizes sparsity in the recommendation dataset.
-Missing Value Analysis.
-Movies without metadata were removed during preprocessing.

🤖 Models Implemented
1️⃣ Matrix Factorization (SVD)

Singular Value Decomposition is used to factorize the user-item interaction matrix.

User × Movie Matrix
↓
Latent Factors
↓
Rating Prediction
Hyperparameter Tuning

We optimized the SVD model using Optuna.

Parameters tuned:

n_factors
learning_rate
regularization
epochs
Evaluation Metrics
RMSE
MAE
Precision@K
Recall@K
NDCG@K

2️⃣ Neural Collaborative Filtering (NCF)

A deep learning model using user and movie embeddings.

Architecture:

User Embedding
│
Movie Embedding
│
Concatenation
│
Dense Neural Network
│
Predicted Rating

Framework used:

PyTorch
📈 Evaluation Metrics
Metric	Purpose
RMSE	Prediction accuracy
MAE	Mean absolute error
Precision@K	Relevant recommendations
Recall@K	Coverage of relevant items
NDCG@K	Ranking quality

These metrics are commonly used in industry recommender systems.

🎮 Interactive Demo

The project includes a command-line demo system.

Run:

python demo/run_demo.py

The demo supports:

1 → Existing user recommendations
2 → Custom user ratings
Example Demo
Select option: 2

Movie title: Lost: Season 1
Rating: 4

Movie title: The West Wing: Season 3
Rating: 5

Output:

Top Recommended Movies

                       title  predicted_rating
0                    Firefly          4.452533
1   Six Feet Under: Season 4          4.424116
2        Pride and Prejudice          4.413784
3              Lonesome Dove          4.403900
4  Finding Nemo (Widescreen)          4.400052
6              CSI: Season 1          4.374846
7         Foyle's War: Set 2          4.369051
8  As Time Goes By: Series 8          4.366117
9                  Inu-Yasha          4.362070

❄️ Cold-Start Handling

For new users:

-User inputs movie preferences.
-System temporarily adds these ratings.
-The collaborative filtering model is retrained.
-Personalized recommendations are generated.

This simulates how real recommendation systems handle new users.

🛠 Technologies Used
Programming
Python
Data Processing
Pandas
NumPy
PyArrow
Machine Learning
Scikit-Learn
Scikit-Surprise
Optuna
Deep Learning
PyTorch
Visualization
Matplotlib
Seaborn
Model Deployment
FastAPI
Docker

⚙️ Installation

Clone the repository:

git clone https://github.com/yourusername/movie-recommendation-system.git

Navigate to the project:

cd movie-recommendation-system

Create environment:

conda create -n recommender python=3.10
conda activate recommender

Install dependencies:

pip install -r requirements.txt

▶️ Running the Project
Step 1 — Parse Data

Run notebook:

01_data_parsing.ipynb
Step 2 — Perform EDA

Run:

02_eda.ipynb
Step 3 — Train SVD Model

Run:

03_svd_experiments.ipynb
Step 4 — Train Neural Collaborative Filtering

Run:

04_ncf_experiments.ipynb
Step 5 — Run Interactive Demo
python demo/run_demo.py

💡 Future Improvements

Possible enhancements:

-Content-based recommendation using movie metadata
-Hybrid recommender system
-Approximate nearest neighbor search
-Real-time streaming recommendations
-Streamlit web interface
-User preference visualization

🎯 Key Learning Outcomes

This project demonstrates:

-End-to-end machine learning pipeline
-Collaborative filtering techniques
-Deep learning recommender models
-Hyperparameter optimization
-Recommender evaluation metrics
-Cold-start problem handling
-Production-ready project structure

👨‍💻 Author

Lakshya Jain

AI / Data Science Enthusiast