"""Reddit post paths and relevance rules, recovered from Orgin/PostRunner.py."""

INPUT_FILE = 'post_data.xlsx'
OUTPUT_FILE = 'post_data_cleaned.xlsx'
SHEET_NAME = 'post data'


# 2. Keywords

# Directly related: Various variants of Kiruna (case-insensitive)
KIRUNA_DIRECT = [
    r'\bkiruna\b',
]

# Indirect related keyword classification
INDIRECT_KEYWORDS = {
    'northern_sweden': [
        r'\bnorthern\s+sweden\b',
        r'\bnorrbotten\b',
        r'\blapland\b',
        r'\bnorrland\b',
        r'\bnordic\s+hinterland\b',
    ],
    'mining': [
        r'\bmining\b',
        r'\bmine\b',
        r'\biron\s+ore\b',
        r'\blkab\b',  # Swedish mining company
        r'\bgruva\b',  # Swedish: mine
        r'\bgruvchocken\b',  # Swedish: mine tremor
        r'\bmalm\b',  # Swedish: ore
        r'\bbergbau\b',  # German: mining
        r'\bminerai\b',  # French: ore
    ],
    'relocation': [
        r'\brelocat',  # relocate, relocation, relocating
        r'\bmoving\b',
        r'\bmove\b',
        r'\bmoved\b',
        r'\bflytta\b',  # Swedish: relocation
        r'\bflytten\b',
        r'\bomläggning\b',
        r'\bumsiedlung\b',  # German: relocation
        r'\bdéplacement\b',  # French: relocation
    ],
    'sami_culture': [
        r'\bsami\b',
        r'\bsámi\b',
        r'\blapp\b',
    ],
    'rare_earth': [
        r'\brare\s+earth\b',
        r'\bsällsynta\s+jordarter\b',  # Swedish
    ],
    'ice_hotel': [
        r'\bice\s+hotel\b',
        r'\bis-hotell\b',  # Swedish
    ],
    'church': [
        r'\bchurch\b',
        r'\bkyrka\b',  # Swedish
        r'\bkirche\b',  # German
    ],
}

# Exclude keywords (even if a post matches the keywords above, if it also matches these patterns it will be considered irrelevant)
EXCLUSION_PATTERNS = [
    r'\bgame\b.*\bdlc\b',  # game DLC
    r'\bnordic\s+horizons\b',  # game
    r'\bcleaning\s+fee\b',
    r'\bend\s+of\s+tenancy\b',
    r'\bsan\s+francisco\b',
    r'\A(?![\s\S]*\bkiruna\b)[\s\S]*\bstockholm\b',  # Stockholm (unless Kiruna is mentioned at the same time)
]


TITLE_COL = "Title"
BODY_COL = None
