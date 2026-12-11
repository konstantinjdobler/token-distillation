"""Regression tests: the pad id can be a real token inside a training sequence.

For GPT-2 style tokenizers there is no dedicated pad token, so `train_embeddings` falls back to
pad == eos, which is also the BOS id that every snippet starts with. Padding must therefore be
identified by position, not by comparing token ids against the pad id.
"""

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from token_distillation.train_loop import collate_fn, train_embeddings, transform_input_token_format

BOS = EOS = 0  # GPT-2 style: bos == eos, no dedicated pad token


class TinyTokenizer:
    def __init__(self, vocab_size):
        self._vocab = {f"t{i}": i for i in range(vocab_size)}
        self.pad_token_id = None
        self.eos_token_id = EOS
        self.eos_token = "t0"
        self.bos_token_id = BOS

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab)


def _config(vocab_size):
    return GPT2Config(
        n_layer=2,
        n_head=2,
        n_embd=16,
        n_positions=32,
        vocab_size=vocab_size,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )


def test_collate_fn_does_not_treat_real_pad_id_tokens_as_padding():
    pad = BOS
    phrase = (5, 6)
    texts = [[[BOS, 3, 5, 6, 4, 7], [BOS, 5, 6, 8]]]
    merged = transform_input_token_format(texts, {phrase: 20}, pad, assigned_new_phrases=[phrase])
    batch = collate_fn(merged, pad_id=pad)

    # BOS (== pad id) is a real token and must be kept; only the trailing fill is padding.
    assert batch["merged_valid_mask"].tolist() == [[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]]
    # student and teacher select the same number of positions per row
    assert batch["merged_valid_mask"].sum(1).tolist() == batch["unmerged_to_merged_mask"].sum(1).tolist()


def test_train_embeddings_with_pad_equal_to_bos():
    torch.manual_seed(0)
    vocab_size = 21  # 20 original tokens + 1 new token (id 20)
    tokenizer = TinyTokenizer(vocab_size)
    model = GPT2LMHeadModel(_config(vocab_size))
    model.get_input_embeddings().weight.data[20] = model.get_input_embeddings().weight.data[[5, 6]].mean(0)
    before = model.get_input_embeddings().weight.data[20].clone()

    phrase = (5, 6)
    snippets = [
        torch.tensor([BOS, 3, 5, 6, 4, 7, 8, 9]),
        torch.tensor([BOS, 11, 12, 5, 6, 13, 14, 15]),
        torch.tensor([BOS, 5, 6, 1, 2, 3, 4, 10]),
        torch.tensor([BOS, 16, 17, 18, 5, 6, 19, 2]),
    ]
    for loss_methods in (["MSE-on-hiddens"], ["MSE-on-logits", "KL-on-logits"], ["MSE-on-hiddens", "CE-auto-weighted"]):
        model = train_embeddings(
            model,
            [snippets],
            {phrase: 20},
            assigned_new_phrases=[phrase],
            tokenizer=tokenizer,
            batch_size=2,
            learning_rate=1e-2,
            loss_methods=loss_methods,
            mixed_precision=False,
            learn_output_with_ce=False,
        )
    assert tokenizer.pad_token_id == BOS
    assert not torch.equal(model.get_input_embeddings().weight.data[20], before)


def test_train_embeddings_loss_is_aligned_when_pad_equals_bos():
    """A 1-token "phrase" whose new embedding is an exact copy of the original token makes student and
    teacher identical, so a correctly aligned loss is exactly zero and the embedding must not move."""
    torch.manual_seed(0)
    vocab_size = 21
    tokenizer = TinyTokenizer(vocab_size)
    model = GPT2LMHeadModel(_config(vocab_size))
    model.get_input_embeddings().weight.data[20] = model.get_input_embeddings().weight.data[5]
    before = model.get_input_embeddings().weight.data[20].clone()
    phrase = (5,)
    snippets = [torch.tensor([BOS, 3, 5, 4, 7]), torch.tensor([BOS, 9, 8, 5, 1])]
    model = train_embeddings(
        model,
        [snippets],
        {phrase: 20},
        assigned_new_phrases=[phrase],
        tokenizer=tokenizer,
        batch_size=2,
        learning_rate=1e-2,
        mixed_precision=False,
        learn_output_with_ce=False,
    )
    torch.testing.assert_close(model.get_input_embeddings().weight.data[20], before)
