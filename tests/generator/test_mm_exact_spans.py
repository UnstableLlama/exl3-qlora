"""
DeepSeek-V4 exact multimodal chunk spans (Job.mm_exact_spans): a reused/cached MMEmbedding
appearing multiple times in a prompt must produce one [start, end) span per occurrence rather
than merging into a single span across intervening text or adjacent repeats. CPU only, no weights.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.architecture.deepseek_v4 import _prepare_image_chunk
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.job import Job
from exllamav3.tokenizer import MMEmbedding

pytestmark = pytest.mark.nogpu


def _make_emb(num_tokens: int, *, align: int = 0, align_phase: int = 0, align_lead: int = 0) -> MMEmbedding:
    return MMEmbedding(
        embeddings = torch.zeros((num_tokens, 1)),
        token_string = torch.full((1, num_tokens), -1, dtype = torch.long),
        align = align,
        align_phase = align_phase,
        align_lead = align_lead,
    )


def _text(n: int, token_id: int = 42) -> torch.Tensor:
    return torch.full((1, n), token_id, dtype = torch.long)


def test_repeated_embedding_separated_by_text():
    emb = _make_emb(8)
    prompt = torch.cat([_text(5), emb.token_string, _text(300), emb.token_string, _text(7)], dim = -1)

    for embeddings in ([emb], [emb, emb]):
        job = Job(input_ids = prompt, embeddings = embeddings)
        assert job.mm_exact_spans(job.sequences[0]) == [(5, 13), (313, 321)]


def test_repeated_embedding_back_to_back():
    emb = _make_emb(6)
    prompt = torch.cat([_text(4), emb.token_string, emb.token_string, _text(3)], dim = -1)

    job = Job(input_ids = prompt, embeddings = [emb, emb])
    assert job.mm_exact_spans(job.sequences[0]) == [(4, 10), (10, 16)]


def test_repeated_single_token_embedding():
    emb = _make_emb(1)
    prompt = torch.cat([_text(2), emb.token_string, emb.token_string, _text(3), emb.token_string], dim = -1)

    job = Job(input_ids = prompt, embeddings = [emb, emb, emb])
    assert job.mm_exact_spans(job.sequences[0]) == [(2, 3), (3, 4), (7, 8)]


def test_repeated_embedding_with_align_lead_and_varying_pad():
    # DeepSeek-V4 style: 3 leading align pad rows + 8 image span rows.
    # Occurrence 1 uses 1 pad row (token_string[:, 2:]); occurrence 2 uses 3 pad rows (token_string[:, 0:]).
    emb = _make_emb(11, align = 4, align_phase = 0, align_lead = 3)
    occ1 = emb.token_string[:, 2:]   # 1 pad row + 8 image rows = 9 tokens
    occ2 = emb.token_string[:, 0:]   # 3 pad rows + 8 image rows = 11 tokens
    prompt = torch.cat([_text(3), occ1, _text(10), occ2, _text(2)], dim = -1)

    job = Job(input_ids = prompt, embeddings = [emb, emb])
    # occ1 starts at 3 (pad at 3, image span at [4, 12)); occ2 starts at 22 (pads at 22..24, image span at [25, 33))
    assert job.mm_exact_spans(job.sequences[0]) == [(4, 12), (25, 33)]


def test_interleaved_distinct_and_repeated_embeddings():
    emb_a = _make_emb(4)
    emb_b = _make_emb(5)
    prompt = torch.cat([
        _text(2),
        emb_a.token_string,
        _text(3),
        emb_b.token_string,
        emb_a.token_string,
        _text(1),
    ], dim = -1)

    job = Job(input_ids = prompt, embeddings = [emb_b, emb_a, emb_a])
    assert job.mm_exact_spans(job.sequences[0]) == [(2, 6), (9, 14), (14, 18)]


def test_prefill_chunks_and_prepare_image_chunk_with_repeated_image():
    emb = _make_emb(11, align = 4, align_phase = 0, align_lead = 3)
    occ1 = emb.token_string[:, 2:]   # 1 pad + 8 image rows
    occ2 = emb.token_string[:, 1:]   # 2 pad + 8 image rows
    prompt = torch.cat([_text(3), occ1, _text(30), occ2, _text(5)], dim = -1)
    # Layout:
    # [0, 4):   3 text + 1 pad  (causal)
    # [4, 12):  occ1 image span (non-causal)
    # [12, 44): 30 text + 2 pad (causal)
    # [44, 52): occ2 image span (non-causal)
    # [52, 56): 4 text (prefill stops at len - 1 = 56, leaving final token for decode)

    chunks = []

    class ProbeModel:
        caps = {"mm_exact_chunks": True}
        g_rope = None

        def prefill(self, *, input_ids, params):
            _prepare_image_chunk(input_ids, params)
            start = int(params["cache_seqlens"].item())
            chunks.append((start, start + input_ids.shape[-1], bool(params.get("nc_chunk", False))))

        forward = prefill

    job = Job(input_ids = prompt, embeddings = [emb, emb])
    seq = job.sequences[0]
    seq.kv_position = 0
    seq.block_index_tensor = torch.tensor([[0]], dtype = torch.int32)
    seq.allocated_pages = [
        SimpleNamespace(
            kv_position = 0,
            phash = None,
            prev_hash = None,
            salt_hash = None,
            sequence = torch.zeros((1, PAGE_SIZE), dtype = torch.long),
            can_revert = False,
        )
    ]
    seq.page_hashes = []
    job.pagetable = SimpleNamespace(all_pages = [])
    job.alt_rope_freqs = None
    job.generator = SimpleNamespace(
        model = ProbeModel(),
        max_chunk_size = PAGE_SIZE,
        recurrent_cache = None,
        pipeline = None,
        cache = None,
        draft_model = None,
        mtp_draft = False,
        prev_ids = 0,
    )

    while not job.is_prefill_done():
        job.prefill([])

    assert chunks == [
        (0, 4, False),
        (4, 12, True),
        (12, 44, False),
        (44, 52, True),
        (52, 56, False),
    ]
