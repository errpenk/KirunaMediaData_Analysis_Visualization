"""Standalone example; no work is performed on import."""

def main():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()

    sentence = "TEST"
    sentiment_scores = analyzer.polarity_scores(sentence)
    print(sentiment_scores)


if __name__ == "__main__":
    main()
