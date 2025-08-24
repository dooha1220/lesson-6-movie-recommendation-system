# main.py
import sys
import time
import random
import pandas as pd
from colorama import init, Fore
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Initialize colorama
# ----------------------------
init(autoreset=True)

# ----------------------------
# Load and preprocess the dataset
# ----------------------------
def load_data(file_path: str = "imdb_top_1000.csv") -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)

        # Ensure required columns exist
        required = ["Series_Title", "Genre", "Overview", "IMDB_Rating"]
        for col in required:
            if col not in df.columns:
                raise KeyError(
                    f"Column '{col}' not found in CSV. "
                    f"Found columns: {list(df.columns)}"
                )

        # Clean up & prepare helper fields
        df["Genre"] = df["Genre"].fillna("")
        df["Overview"] = df["Overview"].fillna("")
        df["IMDB_Rating"] = pd.to_numeric(df["IMDB_Rating"], errors="coerce").fillna(0)

        # Combined features for vectorizer (kept for future similarity uses)
        df["combined_features"] = (df["Genre"] + " " + df["Overview"]).str.strip()

        return df

    except FileNotFoundError:
        print(Fore.RED + f"Error: The file '{file_path}' was not found.")
        sys.exit(1)
    except KeyError as e:
        print(Fore.RED + f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(Fore.RED + f"Unexpected error while reading CSV: {e}")
        sys.exit(1)


movies_df = load_data()

# Precompute TF-IDF / cosine (not strictly needed for the mood filter flow,
# but included to match the screenshots and for future extensions)
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies_df["combined_features"])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# ----------------------------
# Utilities
# ----------------------------
def list_genres(df: pd.DataFrame) -> list[str]:
    """Return a sorted list of unique, trimmed genre tokens."""
    tokens = []
    for val in df["Genre"].dropna():
        parts = [g.strip() for g in str(val).split(",")]
        tokens.extend([p for p in parts if p])
    return sorted(set(tokens))

genres = list_genres(movies_df)

# ----------------------------
# Core recommender (genre/mood/rating)
# ----------------------------
def recommend_movies(
    genre: str | None = None,
    mood: str | None = None,
    rating: float | None = None,
    top_n: int = 5,
):
    """
    Filter by genre & rating; then optionally align with 'mood' by
    checking sentiment polarity of the movie overview.

    Returns:
        list[(title, polarity)] OR a string with an error message.
    """
    if movies_df.empty:
        return "Dataset is empty."

    filtered_df = movies_df.copy()

    # Genre filter (case-insensitive, allows partial match)
    if genre:
        filtered_df = filtered_df[
            filtered_df["Genre"].str.contains(genre, case=False, na=False)
        ]

    # Rating threshold
    if rating is not None:
        filtered_df = filtered_df[filtered_df["IMDB_Rating"] >= float(rating)]

    if filtered_df.empty:
        return "No movies matched your filters."

    # Randomize order to keep results fresh
    filtered_df = filtered_df.sample(frac=1, random_state=random.randint(0, 9999))\
                             .reset_index(drop=True)

    mood_polarity = None
    if mood:
        try:
            mood_polarity = TextBlob(mood).sentiment.polarity
        except Exception:
            mood_polarity = 0.0

    recommendations: list[tuple[str, float]] = []

    for _, row in filtered_df.iterrows():
        overview = row["Overview"]
        if pd.isna(overview) or not str(overview).strip():
            continue

        try:
            polarity = TextBlob(str(overview)).sentiment.polarity
        except Exception:
            polarity = 0.0

        # Simple rule mirroring the screenshot logic:
        # If user mood is negative, still allow positive/neutral movies.
        # If mood not given, accept all.
        allow = False
        if mood_polarity is None:
            allow = True
        else:
            allow = (mood_polarity < 0 and polarity > 0) or (polarity >= 0)

        if allow:
            title = str(row["Series_Title"]).strip()
            if title:
                recommendations.append((title, float(polarity)))
                if len(recommendations) >= top_n:
                    break

    return recommendations if recommendations else "No suitable movie recommendations found."

# ----------------------------
# Presentation helpers
# ----------------------------
def display_recommendations(recs: list[tuple[str, float]], name: str) -> None:
    print(Fore.YELLOW + f"\n🍿 AI-Analyzed Movie Recommendations for {name}:")
    for idx, (title, polarity) in enumerate(recs, start=1):
        sentiment = "Positive 🙂" if polarity > 0 else ("Negative 🙁" if polarity < 0 else "Neutral 😐")
        print(f"{Fore.CYAN}{idx}. {title}  (Polarity: {polarity:.2f}, {sentiment})")

def processing_animation():
    for _ in range(3):
        print(Fore.YELLOW + ".", end="", flush=True)
        time.sleep(0.5)
    print()

# ----------------------------
# Flow
# ----------------------------
def handle_ai(name: str):
    print(Fore.BLUE + "\n🔍 Let's find the perfect movie for you!\n")

    # Show all genres in one line with indexes
    print(Fore.GREEN + "Available Genres: ", end="")
    for idx, g in enumerate(genres, 1):
        print(f"{Fore.CYAN}{idx}:{g}", end="  ")
    print("\n")

    # Ask for genre (index or name)
    while True:
        genre_input = input(Fore.YELLOW + "Enter genre number or name (or press Enter to skip): ").strip()
        if not genre_input:
            genre = None
            break
        if genre_input.isdigit() and 1 <= int(genre_input) <= len(genres):
            genre = genres[int(genre_input) - 1]
            break
        elif genre_input.title() in genres:
            genre = genre_input.title()
            break
        else:
            print(Fore.RED + "Invalid genre. Try again.\n")

    mood = input(Fore.YELLOW + "How do you feel today? (Describe your mood, or press Enter to skip): ").strip()
    mood = mood if mood else None

    # Rating
    rating = None
    rating_in = input(Fore.YELLOW + "Minimum IMDB rating? (e.g., 7.5, or press Enter to skip): ").strip()
    if rating_in:
        try:
            rating = float(rating_in)
        except ValueError:
            print(Fore.RED + "Invalid rating. Ignoring rating filter.")
            rating = None

    # Top-N
    top_n = 5
    top_in = input(Fore.YELLOW + "How many recommendations? (default 5): ").strip()
    if top_in:
        try:
            top_n = max(1, int(top_in))
        except ValueError:
            print(Fore.RED + "Invalid number. Using default 5.")
            top_n = 5

    # First run
    processing_animation()
    recs = recommend_movies(genre=genre, mood=mood, rating=rating, top_n=top_n)
    if isinstance(recs, str):
        print(Fore.RED + recs + "\n")
    else:
        display_recommendations(recs, name)

    # Ask if user wants more
    while True:
        action = input(Fore.YELLOW + "\nWould you like more recommendations? (yes/no): ").strip().lower()
        if action == "no":
            print(Fore.GREEN + f"\nEnjoy your movie picks, {name}! 🎬🍿\n")
            break
        elif action == "yes":
            processing_animation()
            recs = recommend_movies(genre=genre, mood=mood, rating=rating, top_n=top_n)
            if isinstance(recs, str):
                print(Fore.RED + recs + "\n")
            else:
                display_recommendations(recs, name)
        else:
            print(Fore.RED + "Invalid choice. Try again.")

# ----------------------------
# Main
# ----------------------------
def main():
    print(Fore.BLUE + "🎥 Welcome to your Personal Movie Recommendation Assistant! 🎥\n")
    name = input(Fore.YELLOW + "What's your name? ").strip() or "Friend"
    print(Fore.GREEN + f"\nGreat to meet you, {name}!\n")
    handle_ai(name)

if __name__ == "__main__":
    main()
