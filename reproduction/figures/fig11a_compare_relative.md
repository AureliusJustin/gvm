# Fig 11a: ours vs authors

| Method | Side | Median TTFT ms | P99 TTFT ms | Median ITL ms | P99 ITL ms | Diffusion × alone | s/image | Requests |
|---|---|---|---|---|---|---|---|---|
| Exclusive | authors | 103 | 4,975 | 26.1 | 117.5 | 1.00 | 6.25 | 3,256 |
| Exclusive | ours | 71 | 381 | 16.8 | 129.1 | 1.00 | 5.11 | 3,255 |
| TGS | authors | 18,684 | 132,635 | 74.0 | 257.7 | 0.18 | 35.09 | 3,358 |
| TGS | ours | 3,223 | 34,674 | 51.1 | 340.5 | 0.16 | 31.80 | 3,256 |
| GPreempt* | authors | 6,858 | 33,361 | 37.6 | 335.2 | 0.28 | 21.94 | 3,303 |
| GPreempt* | ours | 91 | 616 | 20.8 | 151.5 | 0.31 | 16.54 | 3,256 |
| XSched | authors | 33,971 | 67,946 | 70.0 | 636.4 | 0.31 | 20.28 | 3,292 |
| XSched | ours | 135,116 | 313,286 | 110.3 | 2,605.5 | 0.43 | 11.94 | 2,005 |
| GVM | authors | 116 | 6,471 | 30.5 | 117.8 | 0.31 | 20.14 | 3,217 |
| GVM | ours | 82 | 497 | 21.7 | 144.6 | 0.25 | 20.35 | 3,256 |
| GVM-FT | authors | — | — | — | — | — | — | — |
| GVM-FT | ours | 75 | 444 | 18.3 | 130.2 | 0.30 | 17.33 | 3,274 |
| GVM-AC | authors | — | — | — | — | — | — | — |
| GVM-AC | ours | 80 | 7,845 | 18.3 | 153.7 | 0.30 | 16.93 | 3,273 |

## Success criteria (our runs)

- GPreempt median TTFT = 1× Exclusive (want ≥ 10×): FAIL
- TGS median TTFT = 45× Exclusive (want ≥ 10×, like GPreempt): PASS
- XSched median TTFT = 1906× Exclusive (want ≥ 10×, like GPreempt): PASS
- GVM median TTFT = 1.16×, P99 ITL = 1.12× Exclusive (want ≤ 1.5×): PASS
- GVM diffusion 0.25× vs GPreempt 0.31× (want GVM ≥ GPreempt): FAIL
- GVM-AC diffusion 0.30× vs GVM 0.25× (want ≥): PASS
