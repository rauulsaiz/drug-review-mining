import pytest

from patient_mining.side_effects import review_basket


@pytest.mark.parametrize('text, condition, expected', [
    ("I gained 20 lbs and couldn't sleep", 'Birth Control', ['insomnia', 'weight_gain']),
    ('No nausea at all', 'Birth Control', []),                                          # negated
    ("I didn't get nausea, but it gave me headaches.", 'Birth Control', ['headache']),  # the negation stops at "but"
    ('Headaches were not a problem', 'Depression', []),                                 # negated afterwards
    ('I was worried about weight gain', 'Birth Control', []),                           # hypothetical
    ('It cleared my acne', 'Acne', []),                                                 # the treated condition
    ('It gave me acne', 'Birth Control', ['acne_breakout']),                            # ... but a side effect elsewhere
    ('It gave me horrible anxiety', 'Depression', ['anxiety']),                         # a causal cue overrides the rule
    ('', 'Pain', []),
])
def test_review_basket(text, condition, expected):
    assert review_basket(text, condition) == expected
