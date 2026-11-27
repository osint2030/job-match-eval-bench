

def test_restored_extended_attention_mask_matches_transformers_4_semantics():
    import torch

    from jobmatch.embeddings import _extended_attention_mask

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    ext = _extended_attention_mask(M(), torch.tensor([[1, 1, 0]]))
    assert ext.shape == (1, 1, 1, 3)
    assert ext[0, 0, 0, 0] == 0 and ext[0, 0, 0, 1] == 0
    assert ext[0, 0, 0, 2] == torch.finfo(torch.float32).min
