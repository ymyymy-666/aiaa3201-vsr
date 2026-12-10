### sintel_b

| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |
|---|---|---|---|---|---|---|
| bicubic | interpolation | 29.45 | 0.9318 | 0.2072 | 0.0401 | 0.0152 |
| edsr_flow | CNN + aligned fusion | 33.69 | 0.9616 | 0.0721 | 0.0324 | 0.0130 |
| edsr_lite | single-frame CNN | 33.96 | 0.9641 | 0.0668 | 0.0387 | 0.0147 |
| edsr_temporal | CNN + naive fusion | 32.72 | 0.9579 | 0.0776 | 0.0316 | 0.0135 |
| edvr_lite | Part 2: EDVR-lite | 34.07 | 0.9632 | 0.0648 | 0.0396 | 0.0147 |
| flow_aligned | classical temporal | 29.45 | 0.9319 | 0.1979 | 0.0333 | 0.0134 |
| flow_aligned_usm | classical temporal | 29.49 | 0.9300 | 0.1822 | 0.0350 | 0.0141 |
| hybrid_inst_t0.03 | Part 3: hybrid / pre-fusion | 33.85 | 0.9630 | 0.0686 | 0.0353 | 0.0139 |
| hybrid_learned | Part 3: hybrid / pre-fusion | 33.96 | 0.9641 | 0.0668 | 0.0386 | 0.0147 |
| lanczos | interpolation | 29.41 | 0.9249 | 0.2176 | 0.0404 | 0.0154 |
| prefusion_t0.06 | Part 3: hybrid / pre-fusion | 33.31 | 0.9584 | 0.0829 | 0.0298 | 0.0128 |
| prepost_t0.06 | Part 3: hybrid / pre-fusion | 33.61 | 0.9610 | 0.0752 | 0.0315 | 0.0129 |
| tecogan_lite | Part 2: TecoGAN-lite | 31.34 | 0.9407 | 0.1147 | 0.0397 | 0.0149 |
| tecogan_lite_long | Part 2: TecoGAN-lite | 30.96 | 0.9224 | 0.1233 | 0.0463 | 0.0155 |
| temporal_avg | classical temporal | 29.11 | 0.9288 | 0.2066 | 0.0321 | 0.0140 |
| temporal_avg_usm | classical temporal | 29.20 | 0.9273 | 0.1933 | 0.0344 | 0.0147 |

### wild

| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |
|---|---|---|---|---|---|---|
| bicubic | interpolation | 25.82 | 0.8725 | 0.3424 | 0.0481 | 0.0107 |
| edsr_flow | CNN + aligned fusion | 26.60 | 0.8861 | 0.2381 | 0.0182 | 0.0054 |
| edsr_lite | single-frame CNN | 26.48 | 0.8864 | 0.2273 | 0.0468 | 0.0095 |
| edsr_temporal | CNN + naive fusion | 26.60 | 0.8862 | 0.2363 | 0.0195 | 0.0060 |
| edvr_lite | Part 2: EDVR-lite | 26.57 | 0.8888 | 0.2218 | 0.0460 | 0.0093 |
| flow_aligned | classical temporal | 26.01 | 0.8737 | 0.3376 | 0.0196 | 0.0061 |
| flow_aligned_usm | classical temporal | 25.80 | 0.8721 | 0.3216 | 0.0220 | 0.0068 |
| hybrid_inst_t0.03 | Part 3: hybrid / pre-fusion | 26.60 | 0.8869 | 0.2329 | 0.0275 | 0.0069 |
| hybrid_learned | Part 3: hybrid / pre-fusion | 26.48 | 0.8864 | 0.2274 | 0.0459 | 0.0094 |
| lanczos | interpolation | 25.61 | 0.8649 | 0.3510 | 0.0498 | 0.0114 |
| prefusion_t0.06 | Part 3: hybrid / pre-fusion | 26.58 | 0.8848 | 0.2399 | 0.0132 | 0.0049 |
| prepost_t0.06 | Part 3: hybrid / pre-fusion | 26.60 | 0.8860 | 0.2392 | 0.0166 | 0.0052 |
| tecogan_lite | Part 2: TecoGAN-lite | 25.49 | 0.8626 | 0.3135 | 0.0460 | 0.0098 |
| tecogan_lite_long | Part 2: TecoGAN-lite | 24.26 | 0.8193 | 0.2219 | 0.0523 | 0.0105 |
| temporal_avg | classical temporal | 26.01 | 0.8735 | 0.3415 | 0.0189 | 0.0066 |
| temporal_avg_usm | classical temporal | 25.81 | 0.8716 | 0.3276 | 0.0213 | 0.0073 |

### vid4

| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |
|---|---|---|---|---|---|---|
| bicubic | interpolation | 22.46 | 0.6163 | 0.5280 | 0.0816 | 0.0426 |
| edsr_lite | single-frame CNN | 22.27 | 0.6063 | 0.4094 | 0.0969 | 0.0399 |
| edvr_lite | Part 2: EDVR-lite | 22.40 | 0.6137 | 0.4048 | 0.0972 | 0.0395 |
| edvr_official | Official EDVR, REDS pretrained | 24.76 | 0.7876 | 0.2808 | 0.1102 | 0.0706 |
| prefusion_t0.06 | Part 3: hybrid / pre-fusion | 21.75 | 0.5697 | 0.4650 | 0.0744 | 0.0316 |
| prepost_t0.06 | Part 3: hybrid / pre-fusion | 21.96 | 0.5825 | 0.4446 | 0.0789 | 0.0330 |
| tecogan_lite | Part 2: TecoGAN-lite | 21.62 | 0.5704 | 0.4779 | 0.0887 | 0.0395 |

### reds4

| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |
|---|---|---|---|---|---|---|
| bicubic | interpolation | 26.24 | 0.7333 | 0.4812 | 0.3165 | 0.0960 |
| edsr_lite | single-frame CNN | 26.20 | 0.7343 | 0.3641 | 0.3220 | 0.0946 |
| edvr_lite | Part 2: EDVR-lite | 26.32 | 0.7367 | 0.3660 | 0.3204 | 0.0943 |
| edvr_official | Official EDVR, REDS pretrained | 29.62 | 0.8616 | 0.2369 | 0.3312 | 0.1109 |
| prefusion_t0.06 | Part 3: hybrid / pre-fusion | 24.69 | 0.6697 | 0.4442 | 0.2822 | 0.0777 |
| prepost_t0.06 | Part 3: hybrid / pre-fusion | 25.08 | 0.6864 | 0.4206 | 0.2883 | 0.0793 |
| tecogan_lite | Part 2: TecoGAN-lite | 25.02 | 0.6935 | 0.4220 | 0.3249 | 0.0924 |

### redsval

| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |
|---|---|---|---|---|---|---|
| bicubic | interpolation | 26.41 | 0.7233 | 0.4835 | 0.3070 | 0.0943 |
| edsr_lite | single-frame CNN | 26.35 | 0.7224 | 0.3782 | 0.3129 | 0.0926 |
| edvr_lite | Part 2: EDVR-lite | 26.42 | 0.7241 | 0.3758 | 0.3127 | 0.0924 |
| edvr_official | Official EDVR, REDS pretrained | 29.47 | 0.8475 | 0.2486 | 0.3223 | 0.1093 |
| prefusion_t0.06 | Part 3: hybrid / pre-fusion | 24.73 | 0.6555 | 0.4606 | 0.2701 | 0.0753 |
| prepost_t0.06 | Part 3: hybrid / pre-fusion | 25.14 | 0.6729 | 0.4372 | 0.2776 | 0.0770 |
| tecogan_lite | Part 2: TecoGAN-lite | 25.34 | 0.6897 | 0.4322 | 0.3151 | 0.0904 |

### vimeo90k_proxy

| method | family | PSNR | SSIM | LPIPS | tLPIPS | flicker |
|---|---|---|---|---|---|---|
| bicubic | interpolation | 27.36 | 0.8244 | 0.3237 | 0.1051 | 0.0411 |
| edsr_lite | single-frame CNN | 27.75 | 0.8342 | 0.2078 | 0.1104 | 0.0385 |
| edvr_lite | Part 2: EDVR-lite | 27.84 | 0.8382 | 0.2029 | 0.1101 | 0.0378 |
| edvr_official | Official EDVR, REDS pretrained | 23.19 | 0.7489 | 0.2627 | 0.1497 | 0.0625 |
| prefusion_t0.06 | Part 3: hybrid / pre-fusion | 27.07 | 0.8090 | 0.2373 | 0.0769 | 0.0266 |
| prepost_t0.06 | Part 3: hybrid / pre-fusion | 27.39 | 0.8195 | 0.2242 | 0.0854 | 0.0283 |
| tecogan_lite | Part 2: TecoGAN-lite | 25.99 | 0.7766 | 0.2913 | 0.1137 | 0.0383 |
