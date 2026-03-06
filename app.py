import streamlit as st
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
MOVIES_FILE = "movies.json"
EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.json"


@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)


def build_text(synopsis="", genres="", keywords="", cast="", director=""):
    parts = []
    if synopsis.strip():
        parts.append(f"Synopsis: {synopsis.strip()}")
    if genres.strip():
        parts.append(f"Genres: {genres.strip()}")
    if keywords.strip():
        parts.append(f"Keywords: {keywords.strip()}")
    if cast.strip():
        parts.append(f"Cast: {cast.strip()}")
    if director.strip():
        parts.append(f"Director: {director.strip()}")
    return ". ".join(parts)


def build_database(model):
    with open(MOVIES_FILE, "r", encoding="utf-8") as f:
        movies = json.load(f)

    documents, metadata = [], []
    for movie in movies:
        text = build_text(
            synopsis=movie.get("synopsis", ""),
            genres=", ".join(movie.get("genres", [])),
            keywords=", ".join(movie.get("keywords", [])),
            cast=", ".join(movie.get("cast", [])),
            director=movie.get("director", "")
        )
        documents.append(text)
        metadata.append({"title": movie["title"], "year": str(movie["year"])})

    embeddings = model.encode(documents, show_progress_bar=False)
    np.save(EMBEDDINGS_FILE, embeddings)

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f)


def load_database():
    embeddings = np.load(EMBEDDINGS_FILE)
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return embeddings, metadata


def cosine_search(query_vec, embeddings, metadata, n_results):
    query_norm = query_vec / np.linalg.norm(query_vec)
    matrix_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarities = matrix_norm @ query_norm

    top_indices = np.argsort(similarities)[::-1][:n_results]
    results = []
    for i in top_indices:
        results.append((
            metadata[i]["title"],
            metadata[i]["year"],
            round(float(similarities[i]) * 100, 1)
        ))
    return results


def main():
    st.set_page_config(page_title="Movie Semantic Search", layout="wide")
    st.title("Movie Semantic Search")
    st.caption("Paste a synopsis and any available metadata to find similar titles.")

    model = load_model()

    if not Path(EMBEDDINGS_FILE).exists():
        with st.spinner("Building database for the first time — this takes about 30 seconds..."):
            build_database(model)

    embeddings, metadata = load_database()

    st.subheader("Query")

    synopsis = st.text_area("Synopsis", height=150, placeholder="Paste the synopsis here...")

    col1, col2 = st.columns(2)
    with col1:
        genres = st.text_input("Genres", placeholder="e.g. Action, Drama, Sci-Fi")
        cast = st.text_input("Cast", placeholder="e.g. Tom Hanks, Meryl Streep")
    with col2:
        keywords = st.text_input("Keywords", placeholder="e.g. time travel, heist, space")
        director = st.text_input("Director", placeholder="e.g. Christopher Nolan")

    n_results = st.slider("Number of results", min_value=5, max_value=20, value=10)

    if st.button("Search", type="primary"):
        query_text = build_text(synopsis, genres, keywords, cast, director)

        if not query_text.strip():
            st.warning("Please enter at least a synopsis or some metadata.")
        else:
            with st.spinner("Searching..."):
                query_vec = model.encode([query_text])[0]
                results = cosine_search(query_vec, embeddings, metadata, n_results)

            st.subheader(f"Top {len(results)} Similar Titles")
            rows = [
                {"Rank": i + 1, "Title": title, "Year": year, "Similarity": f"{score}%"}
                for i, (title, year, score) in enumerate(results)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    with st.expander("Add a new movie to the database"):
        st.caption("Use this to grow the database over time.")
        new_title = st.text_input("Title", key="new_title")
        new_year = st.text_input("Year", key="new_year")
        new_synopsis = st.text_area("Synopsis", height=100, key="new_synopsis")
        new_genres = st.text_input("Genres", key="new_genres", placeholder="e.g. Drama, Thriller")
        new_keywords = st.text_input("Keywords", key="new_keywords")
        new_cast = st.text_input("Cast", key="new_cast")
        new_director = st.text_input("Director", key="new_director")

        if st.button("Add to Database"):
            if not new_title.strip() or not new_synopsis.strip():
                st.warning("Title and synopsis are required.")
            else:
                text = build_text(new_synopsis, new_genres, new_keywords, new_cast, new_director)
                new_vec = model.encode([text])

                updated_embeddings = np.vstack([embeddings, new_vec])
                updated_metadata = metadata + [{"title": new_title.strip(), "year": new_year.strip()}]

                np.save(EMBEDDINGS_FILE, updated_embeddings)
                with open(METADATA_FILE, "w", encoding="utf-8") as f:
                    json.dump(updated_metadata, f)

                st.success(f"'{new_title}' added. Database now has {len(updated_metadata)} titles.")
                st.rerun()


if __name__ == "__main__":
    main()
