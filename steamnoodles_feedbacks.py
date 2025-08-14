import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# SETUP
load_dotenv()  # loads .env
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env")
chat = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7, openai_api_key=api_key)

# AGENT 1: Feedback Response Agent
def feedback_response_agent(review_text):
    prompt = ChatPromptTemplate.from_template("""
    You are a polite restaurant feedback assistant.
    1. Read the customer review.
    2. Identify sentiment (positive, negative, neutral).
    3. Write a short, kind reply (max 2 sentences).

    Review: "{review}"
    """)
    formatted_prompt = prompt.format_messages(review=review_text)
    response = chat(formatted_prompt)
    return response.content

# SENTIMENT DETECTION FUNCTION
def detect_sentiment(review_text):
    prompt = ChatPromptTemplate.from_template("""
    Classify the sentiment of the review as Positive, Negative, or Neutral.

    Review: "{review}"
    """)
    formatted_prompt = prompt.format_messages(review=review_text)
    response = chat(formatted_prompt)
    return response.content.strip()

# AGENT 2: Sentiment Visualization Agent (Auto-Detect Columns)
def sentiment_visualization_agent(csv_file, start_date, end_date):
    df = pd.read_csv(csv_file)

    # Try to detect date column
    date_col = None
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            date_col = col
            break
    if not date_col:
        raise ValueError("No date/time column found in dataset.")

    # Try to detect review column
    review_col = None
    for col in df.columns:
        if "review" in col.lower() or "text" in col.lower() or "comment" in col.lower():
            review_col = col
            break
    if not review_col:
        raise ValueError("No review text column found in dataset.")

    # Convert date column
    try:
        df["date"] = pd.to_datetime(df[date_col])
    except:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=["date"])

    # Filter by date range
    mask = (df["date"] >= pd.to_datetime(start_date)) & (df["date"] <= pd.to_datetime(end_date))
    filtered_df = df.loc[mask]

    # Detect sentiment for each review
    filtered_df["sentiment"] = filtered_df[review_col].apply(detect_sentiment)

    # Count and plot
    sentiment_counts = filtered_df.groupby([filtered_df["date"].dt.date, "sentiment"]).size().unstack(fill_value=0)

    sentiment_counts.plot(kind="bar", stacked=False)
    plt.title(f"Sentiment Trend ({start_date} to {end_date})")
    plt.xlabel("Date")
    plt.ylabel("Number of Reviews")
    plt.legend(title="Sentiment")
    plt.tight_layout()
    plt.savefig("sentiment_plot.png")
    print("Sentiment plot saved as sentiment_plot.png")

if __name__ == "__main__":
    print("---- SteamNoodles Feedback Agents ----")

    # Example review
    review = "The noodles were amazing but service was slow."
    reply = feedback_response_agent(review)
    print("Customer Review:", review)
    print("Auto Reply:", reply)

    # Use your dataset & date range
    sentiment_visualization_agent("new_dataset.csv", "2019-05-03", "2019-05-25")
