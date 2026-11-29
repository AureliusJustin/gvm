# Fig 11a: ours vs authors

| Method | Side | Median TTFT ms | P99 TTFT ms | Median ITL ms | P99 ITL ms | Diffusion × alone | s/image | Requests |
|---|---|---|---|---|---|---|---|---|
| Exclusive | authors | 103 | 4,975 | 26.1 | 117.5 | 1.00 | 6.25 | 3,256 |
| Exclusive | ours | 119 | 2,447 | 25.8 | 186.3 | 1.00 | 5.27 | 3,255 |
| TGS | authors | 18,684 | 132,635 | 74.0 | 257.7 | 0.18 | 35.09 | 3,358 |
| TGS | ours | 22,604 | 39,675 | 59.5 | 354.5 | 0.32 | 16.45 | 3,252 |
| GPreempt* | authors | 6,858 | 33,361 | 37.6 | 335.2 | 0.28 | 21.94 | 3,303 |
| GPreempt* | ours | 316 | 19,297 | 47.4 | 265.8 | 0.30 | 17.85 | 3,255 |
| XSched | authors | 33,971 | 67,946 | 70.0 | 636.4 | 0.31 | 20.28 | 3,292 |
| XSched | ours | 110,897 | 322,754 | 109.7 | 2,548.0 | 0.44 | 11.90 | 1,655 |
| GVM | authors | 116 | 6,471 | 30.5 | 117.8 | 0.31 | 20.14 | 3,217 |
| GVM | ours | 325 | 16,574 | 50.7 | 205.0 | 0.24 | 22.12 | 3,252 |
| GVM-FT | authors | — | — | — | — | — | — | — |
| GVM-FT | ours | 134 | 6,103 | 29.9 | 192.7 | 0.28 | 19.15 | 3,273 |
| GVM-AC | authors | — | — | — | — | — | — | — |
| GVM-AC | ours | 13,684 | 66,358 | 52.9 | 202.9 | 0.27 | 19.20 | 3,272 |

## Success criteria (our runs)

- GPreempt median TTFT = 3× Exclusive (want ≥ 10×): FAIL
- TGS median TTFT = 191× Exclusive (want ≥ 10×, like GPreempt): PASS
- XSched median TTFT = 935× Exclusive (want ≥ 10×, like GPreempt): PASS
- GVM median TTFT = 2.74×, P99 ITL = 1.10× Exclusive (want ≤ 1.5×): FAIL
- GVM diffusion 0.24× vs GPreempt 0.30× (want GVM ≥ GPreempt): FAIL
- GVM-AC diffusion 0.27× vs GVM 0.24× (want ≥): PASS
