INPUT_FILE = "Kiruna_file.csv"
TEXT_COLUMN = "content"
OUTPUT_FILE = "vader_results.xlsx"

# Optional. Keep both unset for the existing English-only workflow.
TRANSLATION_COLUMN = None  # Name of a reviewed English column in the input.
MODEL_DIR = None  # Local M2M100 CTranslate2 directory for missing translations.
