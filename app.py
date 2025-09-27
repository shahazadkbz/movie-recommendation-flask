from flask import Flask, render_template, request
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import webbrowser
from threading import Timer

app = Flask(__name__)

# Load dataset (make sure movies.csv is in the project folder)
df = pd.read_csv("movies.csv")

selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']
for feature in selected_features:
    df[feature] = df[feature].fillna('')

def combine_features(row):
    try:
        return ' '.join(row['genres'].split()) + ' ' + ' '.join(row['keywords'].split()) + ' ' + \
               ' '.join(row['tagline'].split()) + ' ' + ' '.join(row['cast'].split()) + ' ' + ' '.join(row['director'].split())
    except:
        return ''

df['combined_features'] = df.apply(combine_features, axis=1)

vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(df['combined_features'])

similarity = cosine_similarity(feature_vectors)

@app.route('/', methods=['GET', 'POST'])
def home():
    recommendations = []
    message = ''
    if request.method == 'POST':
        movie_name = request.form.get('movie_name')
        list_of_all_titles = df['title'].tolist()
        closest_match = difflib.get_close_matches(movie_name, list_of_all_titles, n=1)
        if not closest_match:
            message = "Movie not found. Please check the spelling and try again."
        else:
            movie_name = closest_match[0]
            movie_index = df[df.title == movie_name].index[0]
            similar_movies = list(enumerate(similarity[movie_index]))
            sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)
            for movie in sorted_similar_movies:
                index = movie[0]
                title_from_index = df.iloc[index]['title']
                if title_from_index.lower() != movie_name.lower() and len(recommendations) < 30:
                    recommendations.append(title_from_index)
    return render_template('index.html', recommendations=recommendations, message=message)


if __name__ == '__main__':
    port = 5000
    url = f"http://127.0.0.1:{port}/"
    # Open default browser after 1 second
    Timer(1, lambda: webbrowser.open(url)).start()
    app.run(debug=True, port=port)
