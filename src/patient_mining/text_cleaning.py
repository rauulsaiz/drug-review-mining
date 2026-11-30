"""Cleaning of the raw Drugs.com reviews: HTML codes, whitespace and the condition names broken by the original scraper."""
import html
import re

import pandas as pd


WHITESPACE_PATTERN = re.compile(r'\s+')
NON_ALPHANUMERIC_PATTERN = re.compile(r'[^a-z0-9\s]')
ZERO_WIDTH_SPACE = chr(0x200B)


def clean_review_text(raw_text):
    # readable text: HTML codes fixed, outer quotes, zero-width spaces and extra whitespace removed
    text = html.unescape(html.unescape(str(raw_text)))   # some codes are double-encoded
    text = text.replace(ZERO_WIDTH_SPACE, '').strip().strip('"').strip()
    return WHITESPACE_PATTERN.sub(' ', text)


def normalise_review_text(clean_text):
    # comparison text: lowercase, no punctuation (didn't -> didnt stays one word)
    text = clean_text.lower().replace("'", '')
    text = NON_ALPHANUMERIC_PATTERN.sub(' ', text)
    return WHITESPACE_PATTERN.sub(' ', text).strip()


# Names cut at the start, or split at the letters 'for' (full name confirmed from the drugs reviewed)
CONDITION_NAME_CORRECTIONS = {
    'ibromyalgia': 'Fibromyalgia', 'mance Anxiety': 'Performance Anxiety', 'Pe': 'Performance Anxiety',
    'emale Infertility': 'Female Infertility', 'atigue': 'Fatigue', 'acial Wrinkles': 'Facial Wrinkles',
    'acial Lipoatrophy': 'Facial Lipoatrophy', 'actor IX Deficiency': 'Factor IX Deficiency',
    'ailure to Thrive': 'Failure to Thrive',
    'amilial Cold Autoinflammatory Syndrome': 'Familial Cold Autoinflammatory Syndrome',
    'amilial Mediterranean Feve': 'Familial Mediterranean Fever',
    'cal Segmental Glomerulosclerosis': 'Focal Segmental Glomerulosclerosis', 'eve': 'Fever',
    'ibrocystic Breast Disease': 'Fibrocystic Breast Disease', 'lic Acid Deficiency': 'Folic Acid Deficiency',
    'llicle Stimulation': 'Follicle Stimulation', 'llicular Lymphoma': 'Follicular Lymphoma',
    'unctional Gastric Disorde': 'Functional Gastric Disorder',
    'ungal Infection Prophylaxis': 'Fungal Infection Prophylaxis', 'ungal Pneumonia': 'Fungal Pneumonia',
    'zen Shoulde': 'Frozen Shoulder', 't Care': 'Foot Care',
    'm Pain Disorde': 'Somatoform Pain Disorder', 'Somat': 'Somatoform Pain Disorder',
    'me': 'Glioblastoma Multiforme', 'Glioblastoma Multi': 'Glioblastoma Multiforme',
    'mis': 'Dermatitis Herpetiformis', 'Dermatitis Herpeti': 'Dermatitis Herpetiformis',
    'Hemorrhoids (pramoxine / zinc oxide)': 'Hemorrhoids',
    'Nausea (phosphorated carbohydrate solution)': 'Nausea/Vomiting',
}
# Last words that lost their final 'r', 'o' or 'or' (Bipolar Disorde, Vertig, Brain Tum, ...)
LAST_WORD_CORRECTIONS = {
    'Disorde': 'Disorder', 'Cance': 'Cancer', 'Ulce': 'Ulcer', 'Feve': 'Fever', 'Tum': 'Tumor',
    'Trem': 'Tremor', 'Zoste': 'Zoster', 'Bladde': 'Bladder', 'Othe': 'Other', 'Flutte': 'Flutter',
    'Shoulde': 'Shoulder', 'Vertig': 'Vertigo', 'Impetig': 'Impetigo', 'Versicol': 'Versicolor',
    'Behavi': 'Behavior', 'Posteri': 'Posterior',
}
CUT_LAST_WORD_PATTERN = re.compile(r'\b(' + '|'.join(LAST_WORD_CORRECTIONS) + r')$')
# Pieces of a product name in the condition field (e.g. 'min)' from 'Metformin)'): the condition is unknown
DRUG_NAME_FRAGMENTS = {
    'moterol)', 'moterol / mometasone)', 'mist (', 'min)', 'min / pioglitazone)', 'min / rosiglitazone)',
    'min / saxagliptin)', 'min / sitagliptin)', 'ge (amlodipine / valsartan)',
    'ge HCT (amlodipine / hydrochlorothiazide / valsartan)', 'mulation) (phenylephrine)',
    't Pac with Cyclobenzaprine (cyclobenzaprine)', 'tic (mycophenolic acid)',
    'Women (oxybutynin)', 'Women (minoxidil)',
}


def clean_condition_name(raw_condition):
    # corrected condition name, or None when the value is missing or is not a condition
    if pd.isna(raw_condition):
        return None
    condition = html.unescape(str(raw_condition)).strip()
    if '</span>' in condition or condition in DRUG_NAME_FRAGMENTS:
        return None
    condition = CONDITION_NAME_CORRECTIONS.get(condition, condition)
    return CUT_LAST_WORD_PATTERN.sub(lambda match: LAST_WORD_CORRECTIONS[match.group(1)], condition) or None
