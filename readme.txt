Hybrid Book Recommender System
Overview

This project implements a hybrid book recommendation model that combines collaborative filtering with content-based features. It learns latent user preferences from rating behavior while also incorporating textual information from book titles. The final prediction model blends these signals with user and item bias terms to estimate book ratings.

Key Features

Collaborative filtering using matrix factorization (TruncatedSVD)

Content-based features using TF-IDF on book titles

User and item bias adjustments

Ridge regression for final rating prediction

Hyperparameter tuning with cross validation

Model evaluation using RMSE

Visualization of predictions and error distribution

Data Sources

This project uses the Book-Crossing dataset:

BX-Book-Ratings.csv - user ratings for books

BX_Books.csv - book metadata including titles

Preprocessing includes:

Removing implicit ratings (ratings equal to 0)

Filtering users and books with at least 20 ratings

Creating integer indices for matrix construction

Model Pipeline
1. Collaborative Filtering

Construct a user-item rating matrix

Apply TruncatedSVD with 50 latent factors

Learn user and item latent representations

2. Content-Based Features

Apply TF-IDF to book titles

Represent each book as a text feature vector

3. Bias Modeling

Global mean rating

User average deviation

Item average deviation

4. Hybrid Feature Construction

Each training example includes:

User latent vector

Book TF-IDF vector

User bias

Item bias

5. Prediction Model

Ridge regression trained on hybrid feature vectors

Hyperparameter tuning with GridSearchCV

3-fold cross validation using RMSE

Evaluation

Model performance is evaluated on a held-out test set using root mean squared error (RMSE). Visual diagnostics include:

Actual vs predicted rating scatter plot

Error distribution histogram

Requirements

Python 3.x

Libraries:

pandas

numpy

scikit-learn

matplotlib
