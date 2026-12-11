"""Regression tests for EOS truncation of generated snippets.

The generation prompt is [BOS] + pattern. For tokenizers where BOS == EOS (GPT-2 style), searching the
whole sequence for EOS truncated every snippet at position 0, i.e. all generated snippets were empty.
"""

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from token_distillation.utils import generate_samples_with_patterns


class TinyTokenizer:
    def __init__(self, bos_token_id, eos_token_id):
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)


class FixedGenerationModel:
    """Returns pre-defined generations so EOS placement is deterministic."""

    device = torch.device("cpu")

    def __init__(self, outputs):
        self.outputs = outputs

    def generate(self, input_ids, **kwargs):
        return torch.tensor(self.outputs)


def test_generated_snippets_keep_prompt_when_bos_equals_eos():
    pattern = [5, 6]
    model = FixedGenerationModel(
        [
            [0, 5, 6, 7, 8, 0, 0],  # finished early: EOS (0) at index 5, then padding
            [0, 5, 6, 9, 3, 4, 2],  # no EOS generated
        ]
    )
    out = generate_samples_with_patterns(
        model, TinyTokenizer(bos_token_id=0, eos_token_id=0), {" new": pattern}, num_samples_per_pattern=2, max_length=5
    )
    assert [s.tolist() for s in out[" new"]] == [[0, 5, 6, 7, 8], [0, 5, 6, 9, 3, 4, 2]]


def test_generated_snippets_truncate_at_eos_when_bos_differs():
    pattern = [5, 6]
    model = FixedGenerationModel([[1, 5, 6, 7, 2, 0, 0], [1, 5, 6, 9, 3, 4, 8]])
    out = generate_samples_with_patterns(
        model, TinyTokenizer(bos_token_id=1, eos_token_id=2), {" new": pattern}, num_samples_per_pattern=2, max_length=5
    )
    assert [s.tolist() for s in out[" new"]] == [[1, 5, 6, 7], [1, 5, 6, 9, 3, 4, 8]]


def test_generated_snippets_with_tiny_gpt2_contain_pattern():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=16, n_positions=64, vocab_size=32))
    model.generation_config.pad_token_id = 0
    pattern = [5, 6, 7]
    out = generate_samples_with_patterns(
        model, TinyTokenizer(bos_token_id=0, eos_token_id=0), {" new": pattern}, num_samples_per_pattern=4, max_length=8
    )
    for snippet in out[" new"]:
        assert snippet[:4].tolist() == [0, 5, 6, 7]
        assert 0 not in snippet[1:].tolist()
