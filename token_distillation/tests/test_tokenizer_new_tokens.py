"""Regression tests: new tokens given as a tokenizer must be converted from vocabulary form to text.

Vocabulary entries of byte-level BPE tokenizers look like `ĠKrankenwagen` / `ĠMÃ¤dchen`. Adding them verbatim
produced added tokens that never match real text and made `get_new_phrase_tokenized_ids` fail.
"""

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from token_distillation.tokdist import GPT_BPE_WHITESPACE, TokenDistillation, detect_whitespace_token
from token_distillation.utils import get_new_phrase_tokenized_ids

EOT = "<|endoftext|>"


def _byte_level_bpe(corpus, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=EOT, eos_token=EOT)


SOURCE_CORPUS = ["the car drove to the hospital and the girl saw a butterfly in the garden"] * 50
TARGET_CORPUS = ["der Krankenwagen fuhr schnell und das Mädchen sah einen Schmetterling"] * 50


def _tokdist_with_source(source):
    tokdist = TokenDistillation.__new__(TokenDistillation)
    tokdist.source_tokenizer = source
    tokdist._src_ws = detect_whitespace_token(source)
    tokdist.model_path = "test"
    return tokdist


def test_byte_level_target_tokenizer_tokens_are_added_as_text():
    source = _byte_level_bpe(SOURCE_CORPUS, 300)
    target = _byte_level_bpe(TARGET_CORPUS, 400)
    target_vocab = target.get_vocab()
    assert f"{GPT_BPE_WHITESPACE}Krankenwagen" in target_vocab
    assert f"{GPT_BPE_WHITESPACE}MÃ¤dchen" in target_vocab

    tokdist = _tokdist_with_source(source)
    todo_tokens = tokdist._build_target_tokenizer(target)
    new_tokens = [t for t, _ in todo_tokens]

    assert " Krankenwagen" in new_tokens
    assert " Mädchen" in new_tokens
    assert not any(t.startswith(GPT_BPE_WHITESPACE) for t in new_tokens)
    assert EOT not in new_tokens

    # every new token can be split into source subtokens (this raised AssertionError before)
    for token, _ in todo_tokens:
        ids = get_new_phrase_tokenized_ids(token, source)
        assert source.decode(ids) == token

    # the new tokens are reachable from real text once added
    extended = _byte_level_bpe(SOURCE_CORPUS, 300)
    extended.add_tokens(new_tokens)
    ids = extended.encode(" Krankenwagen", add_special_tokens=False)
    assert ids == [extended.convert_tokens_to_ids(" Krankenwagen")]


def test_tokens_already_in_source_vocab_are_skipped():
    source = _byte_level_bpe(SOURCE_CORPUS, 300)
    tokdist = _tokdist_with_source(source)
    todo_tokens = tokdist._build_target_tokenizer(source)
    assert todo_tokens == []


class SentencePieceLikeTokenizer:
    """Minimal SentencePiece-style tokenizer: the decoder strips the leading whitespace of the first token."""

    def __init__(self, vocab):
        self._vocab = dict(vocab)
        self.all_special_tokens = ["<s>", "</s>", "<unk>"]

    def get_vocab(self):
        return dict(self._vocab)

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).replace("▁", " ").lstrip(" ")


def test_sentencepiece_vocab_form_keeps_leading_space():
    from token_distillation.tokdist import tokenizer_vocab_to_text_tokens

    target = SentencePieceLikeTokenizer({"<s>": 0, "</s>": 1, "<unk>": 2, "<0x0A>": 3, "▁Kranken": 4, "wagen": 5})
    assert tokenizer_vocab_to_text_tokens(target) == [("▁Kranken", " Kranken"), ("wagen", "wagen")]
