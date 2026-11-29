# Phase 2 mechanism probes

| Test | Status | Summary |
|---|---|---|
| T0 env | WARN | driver='575.57.08, NVIDIA RTX 6000 Ada Generation', params={'uvm_perf_promote_2m_faults': '1', 'gvm_per_pid_victims': None, 'gvm_lazy_free': None}, THP='[always] madvise never', missing params ['gvm_per_pid_victims', 'gvm_lazy_free'] |
| T1 accounting | PASS | memory.current=4.50 GiB for 4.00 GiB touched (ratio 1.125) |
| T2 limit.high | PASS | limit 2.00 GiB: settled in 6.033254861831665s, current=2.01 GiB, swap=2.49 GiB, 1 verify sweeps all_ok=True, ~0.21 GiB/s one-way re-fault rate |
| T2b unlimit | INFO | after limit=UNLIMITED: current=4.50 GiB, swap=0.00 GiB |
| T4 timeslice | PASS | solo 891 it/s; share (A,B): default 0.51/0.51, prio 2/10 1.08/0.02, prio 10/2 0.02/1.07 |
| T4b torch launches visible | PASS | nr_submitted_kernels grew by 15880 during the matmul phases (GVM-FT depends on this) |
| T5 freeze | PASS | last tick 0.0 ms after freeze; 0 ticks while frozen; resumed after 10.5 ms |
