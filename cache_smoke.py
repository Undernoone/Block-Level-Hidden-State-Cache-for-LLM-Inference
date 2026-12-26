"""Check block-end gathering and cache reuse on a CUDA device."""
import torch


@torch.inference_mode()
def main():
    device = "cuda"
    cache = torch.empty((400, 3584), dtype=torch.float16, device=device)
    valid = torch.zeros(400, dtype=torch.bool, device=device)
    table = [7, 15, 2, 9]
    states = torch.randn(16, 3584, device=device, dtype=cache.dtype)
    for start, end in [(0, 6), (6, 12), (12, 16)]:
        rows = torch.tensor(table[start // 4:end // 4], device=device)
        offsets = torch.arange(3 - start % 4, end - start, 4, device=device)
        cache.index_copy_(0, rows, states[start:end].index_select(0, offsets))
        valid[rows] = True
        assert valid.sum().item() == end // 4
    torch.testing.assert_close(cache[table], states[3::4], rtol=0, atol=0)
    valid[15] = False
    assert not valid[15].item()
    print(torch.cuda.get_device_name(), cache.nbytes, "bytes; PASS")


if __name__ == "__main__":
    main()
