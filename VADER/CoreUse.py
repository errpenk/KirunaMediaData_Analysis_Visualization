"""Standalone example; no work is performed on import."""

def main():
    # short using
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()

    text = "Kiruna's relocation is an incredible feat of urban planning!"
    result = analyzer.polarity_scores(text)

    print(f"Text: {text}")
    print(f"Result : {result}")


if __name__ == "__main__":
    main()
