# Task list

Milestones follow the proposal's approach. Assign owners (Amir / Joshua) as you go.

## 0. Setup
- [x] Repo scaffold, package layout, tests
- [ ] Collect 5–10 cover photos (PNG, varied content: smooth sky, texture, faces) into `data/covers/`
- [ ] Pick payloads: short text, long text, a small logo image

## 1. LSB embedding
- [x] Text + image payloads with length header (`stego/payload.py`)
- [x] 1–3 bit LSB embed / extract (`stego/lsb.py`)
- [ ] Keyed pseudo-random pixel order (optional)

## 2. DCT embedding
- [ ] YCbCr conversion, embed on Y channel
- [ ] 8x8 block DCT, coefficient-pair bit encoding with strength margin (`stego/dct.py`)
- [ ] Tune coefficient choice and strength (PSNR vs. robustness)
- [ ] Unit test: clean round trip, and survives JPEG q=75

## 3. Attacks
- [x] JPEG, resize, Gaussian noise, brightness, crop (`stego/attacks.py`)
- [ ] Decide how decoding handles cropping (block re-alignment?)
- [ ] Phone photo app round trip (save results in `data/attacked/`)
- [ ] Social media upload / download round trip (which platform?)

## 4. Error-correcting codes (extension)
- [x] Repetition code
- [ ] Hamming(7,4)
- [ ] BER with vs. without ECC, at equal payload

## 5. Steganalysis
- [ ] Chi-square attack (Westfeld & Pfitzmann) (`stego/steganalysis.py`)
- [ ] Embedding-probability vs. image fraction plot
- [ ] Run on cover, LSB, and DCT images
- [ ] (Stretch) RS analysis (Fridrich et al.)

## 6. Results
- [ ] PSNR / SSIM table per method
- [ ] Capacity (bpp) per method
- [ ] BER vs. attack strength curves, especially BER vs. JPEG quality
- [ ] Confirm or reject the hypothesis
- [ ] Demo: decode a message from a posted and downloaded image

## 7. Deliverables
- [ ] Final report (`report/`)
- [ ] Presentation / demo
