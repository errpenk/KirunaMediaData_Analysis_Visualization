"""Local sentence scoring example; no model or tokenizer downloads."""
import re


def main():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    text = (
        "Kiruna is a remarkable city in northern Sweden. "
        "The relocation of the entire city is unprecedented in modern history. "
        "Some residents are excited about the new buildings, while others feel sad about leaving their homes."
    )
    # shortcut: punctuation splitting may split abbreviations; use a local sentence tokenizer for such corpora.
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        print(f"Sentence: {sentence}")
        print(f"Score: {analyzer.polarity_scores(sentence)['compound']:.2f}\n")


if __name__ == "__main__":
    main()
