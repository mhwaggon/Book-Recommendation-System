import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt


#get data for book ratings
ratings = pd.read_csv(
    'BX-Book-Ratings.csv',
    sep=';',
    encoding='latin-1',
    usecols=['User-ID', 'ISBN', 'Book-Rating']
)

#only ratings > 0
ratings = ratings[ratings['Book-Rating'] > 0]

#book ratings and user counts
u_counts = ratings['User-ID'].value_counts()
b_counts = ratings['ISBN'].value_counts()

#remove  users with fewer than 20 ratings and books with fewer than 20 ratings
ratings = ratings[
    ratings['User-ID'].isin(u_counts[u_counts >= 20].index) &
    ratings['ISBN'].isin(b_counts[b_counts >= 20].index)
]

#integer indices for users and books, for building the matrix
ratings['user_idx'] = pd.factorize(ratings['User-ID'])[0]
ratings['book_idx'] = pd.factorize(ratings['ISBN'])[0]


#train test split 80/20
train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)

# Determine the total number of unique users and books after filtering
n_users = ratings['user_idx'].nunique()
n_books = ratings['book_idx'].nunique()


#build the user item training matrix
#initialize all-zero matrix
train_matrix = np.zeros((n_users, n_books))

#populate the matrix: for each
#set the corresponding cell to the rating value
for u, b, r in train_df[['user_idx', 'book_idx', 'Book-Rating']].itertuples(index=False, name=None):
    train_matrix[u, b] = r

#SVD
#svd 50 latent dimensions
svd = TruncatedSVD(n_components=50, random_state=42)

#fit SVD on the training matrix and obtain the user factors
U = svd.fit_transform(train_matrix)

# These represent the item latent factors - use them later for predictions
Sigma = svd.components_


# mean reating
global_mean = train_df['Book-Rating'].mean()

#compute each users average deviation from the global mean
user_means = train_df.groupby('user_idx')['Book-Rating'].mean() - global_mean

#compute each book’s average deviation from the global mean.
item_means = train_df.groupby('book_idx')['Book-Rating'].mean() - global_mean

#TF-IDF
# meta data 
books = pd.read_csv(
    'BX_Books.csv',
    sep=';',
    encoding='latin-1',
    usecols=['ISBN', 'Book-Title']
)

#fit a TF-IDF vectorizer on all book titles
tfidf = TfidfVectorizer(max_features=3000, stop_words='english')
title_mat = tfidf.fit_transform(books['Book-Title']).toarray()  # shape: (total_books_metadata x 3000)

#initialize an all zero array to hold TFIDF features
item_features = np.zeros((n_books, title_mat.shape[1]))

#dictionary mapping each ISBN to its TFIDF vector
isbn2vec = dict(zip(books['ISBN'], title_mat))

#for each unique book index in our filtered ratings, copy the TFIDF vector if available
for idx, isbn in ratings.drop_duplicates('book_idx')[['book_idx', 'ISBN']].values:
    item_features[idx] = isbn2vec.get(isbn, np.zeros(title_mat.shape[1]))


def build_X(df):
    X = []
    for u, b in df[['user_idx', 'book_idx']].itertuples(index=False, name=None):
        #user latent vector
        user_vec = U[u]
        #book TF-IDF vector
        book_vec = item_features[b]
        #user bias
        u_bias = user_means.get(u, 0)
        #item bias
        b_bias = item_means.get(b, 0)
        # create into a 3052 dimensional vector
        X.append(np.hstack([user_vec, book_vec, u_bias, b_bias]))
    return np.array(X)

# training feature matrix and target vector
X_train = build_X(train_df)                 
y_train = train_df['Book-Rating'].values  
#test feature matrix and target vector
X_test = build_X(test_df)                   
y_test = test_df['Book-Rating'].values     


#hyperparameter tuning for Ridge regression
# regularization strengths
param_grid = {'alpha': [0.01, 0.1, 1, 10, 100]}

#3fold cross validation and negative RMSE
grid = GridSearchCV(
    Ridge(),
    param_grid,
    cv=3,
    scoring='neg_root_mean_squared_error'
)

#fit the grid search on the training data to find the best alpha.
grid.fit(X_train, y_train)

#get best alpha
best_alpha = grid.best_params_['alpha']

# cross validation results
cv_results = pd.DataFrame(grid.cv_results_)[['param_alpha', 'mean_test_score']].rename(
    columns={'param_alpha': 'alpha', 'mean_test_score': 'neg_rmse'}
)
print(cv_results)


#ridge with the best alpha from CV, then fit on the full training data
hybrid = Ridge(alpha=best_alpha)
hybrid.fit(X_train, y_train)

#predict ratings on the test set
preds = hybrid.predict(X_test)

#calculate final RMSE on test set
rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f'Final Hybrid+Bias RMSE: {rmse:.4f}')


#scatter plot: actual vs. predicted ratings
plt.figure(figsize=(8, 6))
plt.scatter(y_test, preds, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
plt.xlabel('Actual Rating')
plt.ylabel('Predicted Rating')
plt.title('Hybrid Model Predictions')
plt.show()

#distribution of errors (actual v predicted)
plt.figure(figsize=(8, 6))
plt.hist(y_test - preds, bins=40)
plt.xlabel('Error (Actual - Predicted)')
plt.title('Error Distribution')
plt.show()
