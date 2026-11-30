# 7-day plan (Mon Nov 30 → Sun Dec 6)

Two people, two parallel tracks that only meet through a shared interface, so
nobody blocks the other:

```python
embed(cover: uint8 HxWx3, bits: uint8 array) -> stego uint8 HxWx3
extract(stego) -> bits
```

`stego/lsb.py` already follows it; `stego/dct.py` must too. Experiments loop over
methods, so anything that follows it plugs straight in.

| Track | Owner | Owns |
|---|---|---|
| **A: Embedding & robustness** | Joshua | `stego/dct.py`, `stego/ecc.py`, `experiments/run_robustness.py` |
| **B: Evaluation & detection** | Amir | data, `stego/steganalysis.py`, `experiments/run_imperceptibility.py`, `experiments/run_steganalysis.py`, `experiments/demo.py` |

Already done (scaffold): payloads, LSB, all synthetic attacks, metrics, repetition code.

Workflow: each person works on their own branch (`joshua/...`, `amir/...`), opens a
small PR, and the other reviews. Short sync every evening.

---

## Day 1 – Mon Nov 30
- [ ] **Both:** clone, `pip install -r requirements.txt`, `pytest` passes
- [ ] **Amir:** collect 6–8 PNG cover photos (smooth sky, texture, faces, text) into `data/covers/`, plus payloads (short text, ~1 KB text, small logo) into `data/payloads/`; share them with Joshua (they're gitignored, so use a shared drive)
- [ ] **Joshua:** DCT embed/extract on the Y channel, one bit per 8x8 block, clean round trip passes a unit test

## Day 2 – Tue Dec 1
- [ ] **Joshua:** tune coefficient pair and `strength`; DCT must survive JPEG q=75 with BER < 5%; add test
- [ ] **Amir:** chi-square attack (`chi_square_test`, `chi_square_sweep`) with a test: high probability on full LSB stego, low on cover

## Day 3 – Wed Dec 2
- [ ] **Joshua:** add DCT to `METHODS` in `run_robustness.py`; first BER vs. JPEG quality plot (LSB vs. DCT)
- [ ] **Amir:** extend `run_imperceptibility.py` with DCT rows; PSNR/SSIM/bpp table for all covers
- [ ] **Checkpoint (evening):** hypothesis check. Does LSB fail and DCT survive moderate JPEG? Adjust if not.

## Day 4 – Thu Dec 3
- [ ] **Joshua:** Hamming(7,4) encode/decode with tests; add `lsb+ham`, `dct+rep3`, `dct+ham` variants to robustness runs
- [ ] **Amir:** `run_steganalysis.py`: detection probability for cover, LSB (varying payload), DCT; embedding-probability plot

## Day 5 – Fri Dec 4
- [ ] **Joshua:** full robustness sweep (all attacks × methods × ECC); final figures in `results/figures/`; decide crop handling (or document it as a failure case)
- [ ] **Amir:** real-world round trips: phone photo app, social media upload/download (`data/attacked/`), decoded with the best DCT+ECC method; get the demo script working end to end

## Day 6 – Sat Dec 5: write-up
- [ ] **Joshua:** report sections for Methods (LSB, DCT, ECC) and Robustness results
- [ ] **Amir:** report sections for Imperceptibility/Capacity, Steganalysis, Real-world demo
- [ ] **Both:** intro, conclusion (hypothesis confirmed or not), references

## Day 7 – Sun Dec 6: finish
- [ ] **Both:** slides (each presents their own track), rehearse the live demo, final proofread, submit
- [ ] Buffer for anything that slipped

---

## Cut list (if behind schedule, drop in this order)
1. RS analysis / keyed pixel order (stretch goals, not in the plan above)
2. Image payloads (text only)
3. Hamming(7,4) (keep repetition only)
4. Phone-app round trip (keep social media only)
