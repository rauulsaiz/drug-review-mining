"""Rule-based side-effect extractor: from a free-text review to its basket of side effects.

A lexicon of 57 concepts and 450 lay phrasings ("couldn't sleep", "gained 20 lbs") is compiled into one regular
expression. Mentions that are negated, hypothetical or the treated condition itself are dropped (NegEx-style rules).

>>> review_basket("I didn't get nausea, but it gave me headaches.", 'Birth Control')
['headache']
"""
import bisect
import json
import re
from functools import lru_cache
from pathlib import Path

LEXICON_PATH = Path(__file__).parent / 'data' / 'side_effect_lexicon.json'
NEGATION_WINDOW = 5               # tokens before a match in which a negation counts (NegEx uses 5)
HYPOTHETICAL_WINDOW = 6           # tokens before a match in which "worried about", "heard" counts


def load_lexicon(path):
    # the list of concept dicts stored in the JSON file
    with open(path, encoding='utf-8') as f:
        return json.load(f)['concepts']


NUMBER_WORDS = ('one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|'
                'thirty|forty|fifty|a few|a couple of|a couple|several|many')
QUALIFIER = r"(?:(?:about|almost|over|nearly|around|like|at least|up to|probably)\s+)?"
NUMBER = rf"{QUALIFIER}(?:\d+(?:\.\d+)?|{NUMBER_WORDS})"
MANY = (rf"{QUALIFIER}(?:1\.\d+|[2-9](?:\.\d+)?|[1-9]\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"fifteen|twenty|thirty|a few|a couple of|a couple|several|many)")
NDAYS = rf"{QUALIFIER}(?:[1-9]\d+|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty)"
UNIT = r"(?:lbs?|pounds?|kgs?|kilos?|kilograms?)"
GAP = r"(?:(?!(?:no|not|never|nothing)\b)[a-z0-9']+[\s-]+){0,3}"   # up to 3 words that are not negations
PLURAL = r"(?:s|es)?"
SPACE = r"[\s-]+"          # "light headed" also matches "light-headed"
PLACEHOLDERS = {'<n>': NUMBER, '<many>': MANY, '<ndays>': NDAYS, '<unit>': UNIT, '<...>': GAP}


def variant_to_regex(variant, not_followed_by=()):
    # 'gained <n> <unit>' -> a regex string
    tokens = variant.lower().split()
    not_followed_by = list(not_followed_by) + [t[1:] for t in tokens if t.startswith('!')]   # trailing "!word" tokens
    tokens = [t for t in tokens if not t.startswith('!')]
    regex = ''
    for i, token in enumerate(tokens):
        if i > 0 and tokens[i - 1] != '<...>':      # the gap already ends with a space
            regex += r'\s*' if token == '<unit>' else SPACE
        regex += PLACEHOLDERS.get(token) or re.escape(token)
    if tokens[-1] not in PLACEHOLDERS:
        regex += PLURAL
    regex = r'\b' + regex + r'\b'
    if not_followed_by:
        regex += '(?!' + '|'.join(r'\s+' + re.escape(w) + r'\b' for w in not_followed_by) + ')'
    return regex


class CompiledLexicon:
    #One big regex is created with the context rules of the concepts
    def __init__(self, concept_list):
        variants = [(variant, c['concept'], variant_to_regex(variant, c.get('not_followed_by', ())))
                    for c in concept_list for variant in c['variants']]
        variants.sort(key=lambda v: len(v[0]), reverse=True)       # longest first
        # Speed: group the alternatives by first letter, so at each position the regex engine only
        # tries the variants that can start there. Variants starting with a placeholder have no shortcut.
        by_first_letter, self.concept_of_group = {}, {}
        for i, (variant, concept, regex) in enumerate(variants):
            key = '' if variant.startswith('<') else variant[0]
            by_first_letter.setdefault(key, []).append(f'(?P<v{i}>{regex})')
            self.concept_of_group[f'v{i}'] = concept
        self.pattern = re.compile(r'\b(?:' + '|'.join(
            (f'(?={re.escape(letter)})' if letter else '') + '(?:' + '|'.join(alternatives) + ')'
            for letter, alternatives in sorted(by_first_letter.items())) + ')')
        self.concepts = [c['concept'] for c in concept_list]
        self.negation_in_pattern = {c['concept'] for c in concept_list if c.get('negation_in_pattern')}
        self.only_conditions = {c['concept']: set(c['only_conditions']) for c in concept_list if 'only_conditions' in c}
        self.elsewhere_counts_as = {c['concept']: c['elsewhere_counts_as'] for c in concept_list if 'elsewhere_counts_as' in c}
        self.not_preceded_by = {c['concept']: set(c['not_preceded_by']) for c in concept_list if 'not_preceded_by' in c}
        self.requires_in_clause = {c['concept']: re.compile(r'\b(?:' + '|'.join(map(re.escape, c['requires_in_clause'])) + r')')
                                   for c in concept_list if 'requires_in_clause' in c}


@lru_cache(maxsize=1)
def default_lexicon():
    # the final lexicon (v3), shipped with the package
    return CompiledLexicon(load_lexicon(LEXICON_PATH))


INDICATION_EXCLUSIONS = {
    'Acne': {'acne_breakout'},
    'Depression': {'depressed_mood', 'anxiety'},   # anxiety: usually a co-treated condition ("for my depression and anxiety")
    'Pain': {'muscle_joint_pain'},
    'Birth Control': set(),
}
# An excluded concept still counts if the words around it say the drug caused it. The causal cue must be
# close (8 tokens before, 6 after, same clause) and a cue of indication in the clause cancels it.
OVERRIDE_BEFORE, OVERRIDE_AFTER = 8, 6
INDICATION_OVERRIDES = {
    ('Depression', 'anxiety'): re.compile(
        r"\b(?:gave me|giving me|given me|caused|causing|made me|made my|makes me|"
        r"triggered|brought on|started having|started getting|began having|began to have|"
        r"became|more anxious|more anxiety|went up|increased|worse|worsened|side effects?)\b"),
}
INDICATION_CUES = re.compile(
    r"\b(?:help(?:ed|s|ing)? (?:with|my)|good for|great for|works? for|worked for|"
    r"for (?:my )?(?:depression|anxiety)\w*|treat(?:s|ed|ing|ment)?|diagnosed|struggl\w* with|"
    r"suffer\w* (?:from|with)|history of|prescribed|decreas\w*|reduc\w*|less anxi\w*)\b")
CLAUSE_BOUNDARY = re.compile(r"[.!?;\n]+|\b(?:but|however|although|though|except|aside from|apart from)\b")
TOKEN = re.compile(r"[a-z0-9']+")
PRE_NEGATION = re.compile(
    r"\b(?:no|not|never|without|none|zero|nor|"
    r"didn't|don't|doesn't|haven't|hasn't|hadn't|wasn't|weren't|isn't|aren't|won't|"
    r"free of|lack of|absence of|no sign of)\b")
PSEUDO_NEGATION = re.compile(
    r"\b(?:not only|not just|no doubt|not sure if|no wonder|never been so|never had such|never had so|never felt so)\b")
POST_NEGATION = re.compile(
    r"^\W*(?:(?:was|were|is|are|has been|have been)\s+)?(?:not|never)\s+(?:an?\s+|any\s+)?(?:issue|problem|concern)\b"
    r"|^\W*(?:wasn't|weren't|isn't|aren't|hasn't been|haven't been)\s+(?:an?\s+|any\s+)?(?:issue|problem|concern)\b"
    r"|^\W*(?:is|was|are|were)\s+gone\b"
    r"|^\W*:?\s*none\b")
HYPOTHETICAL = re.compile(
    r"\b(?:worried|worry|afraid|scared|feared|fear of|heard|read|reviews|warned|"
    r"may cause|might cause|can cause|could cause|risk of|in case)\b")
APOSTROPHES = re.compile(r"[‘’ʼ`´]|&#0?39;")
MISSING_APOSTROPHE = re.compile(r"\b(don|didn|doesn|isn|wasn|weren|aren|haven|hasn|hadn|couldn|wouldn|shouldn|won|can)t\b")


def normalise(text):
    # lowercase, unify apostrophes and restore the apostrophe in "dont", "cant"...
    text = APOSTROPHES.sub("'", str(text).lower())
    text = MISSING_APOSTROPHE.sub(r"\1't", text)
    return re.sub(r"[ \t]+", " ", text)


def clause_spans(text):
    # (starts, ends): the character span of every clause
    starts, ends = [0], []
    for m in CLAUSE_BOUNDARY.finditer(text):
        ends.append(m.start())
        starts.append(m.end())
    ends.append(len(text))
    return starts, ends


def extract_mentions(text, condition=None, lexicon=None):
    """One dict per lexicon match in the review, with its filter flags (positions refer to normalise(text))."""
    lexicon = lexicon or default_lexicon()
    text = normalise(text)
    starts, ends = clause_spans(text)
    excluded_here = INDICATION_EXCLUSIONS.get(condition, set())
    mentions = []
    for m in lexicon.pattern.finditer(text):
        concept = lexicon.concept_of_group[m.lastgroup]
        i = bisect.bisect_right(starts, m.start()) - 1
        clause_start, clause_end = starts[i], ends[i]
        before = TOKEN.findall(text[clause_start:m.start()])

        # context rules of the lexicon: these cancel the match altogether
        if before and before[-1] in lexicon.not_preceded_by.get(concept, ()):
            continue        # "passing blood clots" is menstrual, not thrombosis
        required = lexicon.requires_in_clause.get(concept)
        if required and not required.search(text[clause_start:clause_end]):
            continue        # "ten times worse" only counts if the clause is about acne / skin
        allowed = lexicon.only_conditions.get(concept)
        if allowed is not None and condition not in allowed and concept in lexicon.elsewhere_counts_as:
            concept = lexicon.elsewhere_counts_as[concept]   # acne_worsening outside Acne = acne_breakout

        negation_window = PSEUDO_NEGATION.sub(' ', ' '.join(before[-NEGATION_WINDOW:]))
        negated = bool(PRE_NEGATION.search(negation_window) or POST_NEGATION.match(text[m.end():clause_end]))
        hypothetical = bool(HYPOTHETICAL.search(' '.join(before[-HYPOTHETICAL_WINDOW:])))

        allowed = lexicon.only_conditions.get(concept)
        is_indication = concept in excluded_here
        override = INDICATION_OVERRIDES.get((condition, concept))
        if is_indication and override is not None:
            after = TOKEN.findall(text[m.end():clause_end])[:OVERRIDE_AFTER]
            near = ' '.join(before[-OVERRIDE_BEFORE:] + [m.group()] + after)
            if override.search(near) and not INDICATION_CUES.search(text[clause_start:clause_end]):
                is_indication = False        # "this drug gave me panic attacks"
        excluded = is_indication or (allowed is not None and condition not in allowed)
        mentions.append({'concept': concept, 'matched_text': m.group(), 'start': m.start(), 'end': m.end(),
                         'negated': negated, 'hypothetical': hypothetical, 'excluded_indication': excluded,
                         'kept': not (negated or hypothetical or excluded)})
    return mentions


def build_basket(mentions):
    # sorted list of concepts with at least one kept mention
    return sorted({m['concept'] for m in mentions if m['kept']})


def review_basket(text, condition=None, lexicon=None):
    return build_basket(extract_mentions(text, condition, lexicon))
