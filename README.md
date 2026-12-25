# Anime_Recommendation_System

A Streamlit app that recommends anime similar to one you already like. Pick a title and it lists the ten closest matches with their ratings.

## How it works

The recommendations are content-based and use genres only:

1. Each title's genres are turned into TF-IDF features (single genres up to three-word combinations).
2. A sigmoid kernel from scikit-learn scores how similar every pair of titles is.
3. The app sorts those scores for your title and shows the top ten.

It does not use other people's ratings or watch history. The features and scores are saved with Joblib after the first run, so later starts are faster.

## Run it

```bash
git clone https://github.com/5ham5h33r/Anime_Recommendation_System.git
cd Anime_Recommendation_System
pip install -r requirements.txt streamlit joblib
streamlit run anime_rec_sys.py
```

**Built with** Python, Streamlit, scikit-learn, pandas and Joblib.
