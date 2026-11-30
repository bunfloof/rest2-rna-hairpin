# Replica-exchange MD of a pseudouridine RNA hairpin

## What this is

A Hamiltonian replica-exchange (REST2) molecular dynamics study of a 12-nucleotide RNA hairpin `GGAC-ΨUCG-GUCC` with pseudouridine (Ψ) at the first loop position. Fourteen copies of the system run at different strengths of the solute interactions and periodically try to swap so that the unscaled copy can cross barriers it would not cross on its own.

### Question and Answer

Do two sets of replicas, started from different loop structures, arrive at the same answer? 

**They do not.**

## Why it was run

The run was one step in a larger question. Optical-melting measurements report that replacing Ψ with N1-methylpseudouridine (m¹Ψ), which differs by one methyl group, has opposite effects at two neighbouring positions of this hairpin's loop. By the published fits, at 37 °C folding becomes about 1.9 kcal/mol less favourable when the change is made at the first loop position and about 0.8 kcal/mol more favourable at the second (Ψ data: Shabangu et al. 2026; m¹Ψ data: Kierzek et al. 2026). The project was looking for a molecular explanation.

One clue was a hydrogen bond. In some loop shapes, Ψ can use its N1 hydrogen to bond to the phosphate of the nucleotide before it. In m¹Ψ a methyl group takes that hydrogen's place, so the bond is impossible. The idea to test was whether losing this contact makes the RNA favor a different loop shape depending on where the modification sits.

This run tested a prerequisite, not the idea itself. Both networks simulate exactly the same RNA, with Ψ at the first loop position, and were started on purpose in different loop shapes. Earlier runs had kept a strong memory of their starting shape. The hope was that each network would move among the shapes often enough for both to tell roughly the same story about which shapes the RNA favours. The plan written before the run ([`PLAN.txt`](src/rest2_rna_ions_v1/PLAN.txt)) calls it "a sampling-feasibility question, not a chemistry, folding-free-energy or publication claim".

## Result

![Replica paths and reference observations](figures/01_resident_and_reference_chronology.png)

- **Top row:** one line per replica, coloured by loop structure (blue = structure A, orange = structure B).
- **Middle row:** where each replica sits on the scaling ladder (λ = 1 is the real system).
- **Thin strip "λ1 regions":** what the unscaled system saw.

| | Network 1 | Network 2 |
|---|---|---|
| Starting structures | all replicas in A | alternating alternative structures (H_D, H_L) |
| Frames in A at λ = 1 (of 4,000) | 3,744 | 1,144 |
| Frames in B at λ = 1 (of 4,000) | 0 | 1,276 |
| Exchange attempts / accepted | 26,000 / 1,095 (4.2%) | 26,000 / 1,076 (4.1%) |
| Acceptance per neighbouring pair | 2.1% to 6.8% | 2.4% to 6.0% |

The two networks disagree, and the second one drifts from B towards A during the run. The run is therefore **not converged** and gives no equilibrium populations. The exchange acceptance of about 4% is low, so a ladder with more, closer-spaced replicas would be needed.

### What this means for the original question

The runs finished without errors, but the outcome fell short of what we hoped for. This is a negative result and will be reported as one.

- **The networks did not agree on the contact.** At λ = 1, network 1 shows the Ψ–phosphate hydrogen bond in 0 of 4,000 frames and network 2 in 1,385 of 4,000.
- **The 1,385 frames are the starting structure persisting.** The H_D starting structure already contains the bond (N1···O distance 0.26 to 0.28 nm in the first saved frame of all seven H_D replicas). The 1,385 frames come from three of those replicas and all fall in the first half of the run. The second half of the run has no bonds. By the last 0.5 ns, four of the seven H_D replicas had lost the bond.
- **The bond can form in this model, but it was seen forming only at scaled λ.** Three replicas that started without it showed it (in 427, 517 and 4 frames). None of these replicas ever visited λ = 1.

The per-replica numbers are in [`results/phosphate_contact_by_replica.csv`](results/phosphate_contact_by_replica.csv), made by `tools/contact_by_replica.py`. The bond is counted when the N1···OP2 distance is at most 0.35 nm and the N–H···O angle is at least 135°.

The biological hypothesis is still open. What the run settled is whether there was enough evidence to claim that mechanism, and there was not. The comparison the hypothesis needs, the same simulations with m¹Ψ and with the modification at the second loop position, was not attempted, because the sampling test that had to come first did not pass.

## How it was run

| | |
|---|---|
| System | 5,596 atoms: RNA (382), 43 Na⁺, 32 Cl⁻, 1,713 waters |
| Replicas | 14 per network, λ from 1.0 to 0.517 (effective 310 K to 600 K, geometric spacing) |
| Scaled region | RNA and all ions (457 atoms) |
| Length | 200 ps preparation + 2,000 ps with exchange, per replica with 1 fs time step |
| Exchange | every 1 ps between neighbouring replicas |
| Total | 61.6 ns, 123,200 saved frames, 52,000 exchange attempts |
| Software | Python, OpenMM 8.6.1, OpenCL platform, mixed precision |
| Hardware | one NVIDIA RTX A1000 laptop GPU (4 GB), Windows 11 |
| Wall time | 10.7 h (network 1) and 14.4 h (network 2, including 3.4 h of pauses) |
| Throughput | about 68 ns/day summed over replicas, so about 4.9 ns/day per replica |

## GPU analysis: sodium ions around the phosphates

`ion_gr/` holds a pair-distribution program written for this course, modelled on the class programs `pdf0.c` (serial) and `pdf.cu` (CUDA). From the saved frames it computes g(r) between the RNA's phosphate oxygens and the Na⁺ ions.

### What changes relative to the class program

| `pdf.cu` | `ion_gr/gr.cu` |
|---|---|
| one group of atoms | two groups: 22 phosphate oxygens and 43 Na⁺ |
| one configuration | 112,000 frames, sent to the GPU in batches of 16,384 |
| rectangular box, `SignR()` | rhombic-dodecahedron box that changes every frame. `PairDist()` subtracts whole box vectors |
| one histogram | one histogram per frame category (ladder level, time window or loop structure) |
| grid x and y both divide the atoms | grid x divides the frames, grid y divides the pairs inside a frame |
| `float` histogram | 32-bit integer counters updated with `atomicAdd()`, summed on the host |

### Result

![Na+ around the phosphate oxygens](figures/06_ion_phosphate_gr.png)

- **Left:** g(r) has a first peak at 0.225 nm, where the ion touches the oxygen, and a second at 0.46 nm, with one water molecule in between.
- **Middle:** direct contacts fall from 4.4 per frame in the real system (λ = 1) to 1.5 at the top of the ladder (λ = 0.52). The ions are part of the scaled region, so scaling weakens the attraction between Na⁺ and the phosphates.
- **Right:** in the real system the count had not settled within 2 ns. It moved from 4.6 to 3.6 in network 1 and from 5.5 to 3.7 in network 2. This is a second sign, besides the loop structures, that the run is not converged.

**Loops A and B.** Pooled over the run, loop-B frames show more contacts than loop-A frames (5.2 against 3.9 to 4.0 per frame). This is not evidence that the loop structure changes ion binding. Almost all B frames come from the first half of network 2, where the count was 5.2 to 5.5 over all frames, and most of that network's A frames come from its last quarter, where it was 3.7. Loop structure and time are confounded, and this run cannot separate them.

The numbers behind the figure are in `ion_gr/results/contacts_summary.csv`. No uncertainties were estimated.

![Loop structures A and B with their sodium ions](figures/07_loop_structures_vmd.png)

Loop structure A (left, loop in blue) and B (right, loop in orange), drawn with VMD by `ion_gr/view_ions.tcl`. Red: phosphate oxygens. Purple: Na⁺, large where it touches a phosphate oxygen. These are two single frames, and the number of ions in contact changes from frame to frame, so the difference between the two pictures is not a result. Water is not shown because it was not stored with these frames.

### How it was checked

| Check | Outcome |
|---|---|
| `gr0.c` against an independent numpy calculation (`check_gr.py`) | identical pair counts in every bin, for the state, window and ladder data sets |
| `PairDist()` against a brute-force search over 125 periodic images | no disagreement below 1.4 nm in 200 sampled frames |
| `gr.cu` logic, each GPU thread run in turn on a CPU with a stand-in for the CUDA runtime | output files identical to those of `gr0.c` for all four data sets |
| `gr.cu` compiled with `nvcc` 13.5 and run on an NVIDIA RTX A1000 | pair counts and g(r) tables identical to those of `gr0.c` for all four data sets |

The last row holds for a build with `-fmad=false`, which stops the GPU compiler from fusing a multiply and an add into one instruction. Without that flag, about one pair in a million lands in the neighbouring histogram bin. The GPU rounds differently, so the totals still agree.

### Timing

| Data set | Pairs | CPU, one core (`gr0`) | GPU (`gr`) | Speedup |
|---|---|---|---|---|
| ladder: phosphate O × Na⁺, 112,000 frames | 1.06 × 10⁸ | 0.78 s | 0.019 s | 42× |
| benchmark: all RNA atoms × all ions, 112,000 frames | 3.21 × 10⁹ | 23.1 s | 0.28 s | 83× |

- **Machine:** one laptop, Intel Core i7-12800H and NVIDIA RTX A1000 Laptop GPU (4 GB), Windows 11.
- **What is timed:** the pair loop. For the GPU this includes copying the frames to the device and the histogram back. Reading the file is excluded for both.
- **GPU start-up:** creating the CUDA context and allocating device memory takes a further 0.07 s, once per run. Counting it, the speedups are 10× and 67×.
- **CPU build:** the faster of two compilers is shown (clang through `zig cc` 0.17.1, `-O2`). The Microsoft compiler (`cl /O2`, MSVC 14.51) took 1.26 s and 36.8 s.
- **Repeats:** medians of three to seven runs. One complete run is recorded in `ion_gr/results/run_laptop_rtx_a1000.txt`.

### Running it

```
gcc -O2 -o gr0 gr0.c -lm
nvcc -O2 -fmad=false -o gr gr.cu
mkdir -p results
./gr0 data/window_OP_NA.bin results/window_OP_NA_cpu
./gr  data/window_OP_NA.bin results/window_OP_NA_gpu
python check_gr.py data/window_OP_NA.bin results/window_OP_NA_gpu_hist.txt
```

The results above were produced on Windows with `cl /O2 gr0.c` and `nvcc -O2 -arch=sm_86 -fmad=false -o gr.exe gr.cu`. The extra `-arch=sm_86` builds for that GPU directly. It was needed because the laptop's graphics driver (CUDA 13.2) is older than the compiler (CUDA 13.5).

`gr.sl` is a Slurm script for CARC Discovery, modelled on the course's `pdf.sl`. It has not been run there.

Two small frame files (`state_OP_NA.bin` and `window_OP_NA.bin`, 6 MB each) are in the repository. The ladder (86 MB) and benchmark (589 MB) files are built from the raw run with `export_frames.py`.

## Repository layout

| Path | Contents |
|---|---|
| `src/rest2_rna_ions_v1/` | Replica-exchange runner (`run.py`), Hamiltonian scaling (`tempering.py`), analysis and validation scripts, the run plan (`PLAN.txt`) |
| `src/stationary_AB_sources_v1/prepared_v2/` | Inputs: OpenMM system XML, topology, starting structures |
| `src/` (other folders) | Helper modules imported by the runner and analysis scripts. The folder names are kept so the imports resolve |
| `ion_gr/gr0.c`, `gr.cu`, `gr_common.h` | Serial and CUDA g(r) programs and the code they share |
| `ion_gr/gr.sl` | Slurm script that compiles and runs both on CARC Discovery (not yet run there) |
| `ion_gr/export_frames.py`, `check_gr.py`, `plot_gr.py` | Build the frame files from the raw run, check a result against numpy, draw figure 6 |
| `ion_gr/export_pdb.py`, `view_ions.tcl` | Write the two-structure PDB and show it in VMD (figure 7) |
| `ion_gr/data/`, `ion_gr/results/`, `ion_gr/vmd/` | Frame files, g(r) tables from the CPU and GPU programs with the run log, the PDB for VMD |
| `results/` | Run report, campaign conclusion, exchange and timing summaries, per-replica contact table, data behind figure 1 |
| `figures/` | Five figures from the run, the g(r) figure (6) and the VMD image (7) |
| `tools/summarize_run.py` | Builds the exchange and timing summaries in `results/` from the raw logs |
| `tools/contact_by_replica.py` | Builds the per-replica Ψ–phosphate contact table in `results/` from the raw frames |

## Limitations

- Sampling is not converged (see Result).
- The stability differences that motivated the project are 37 °C values extrapolated from melting transitions above 70 °C. This repository does not test them.
- The Ψ parameters come from the AMBER modified-nucleotide set with a published torsion correction, where their ring bond lengths are under question and have not been validated here.
- The loop regions A and B are definitions made for this project, not experimental observables.
- The ion results carry no error bars, and successive frames are correlated in time.

## References

- L. Wang, R. A. Friesner, B. J. Berne, "Replica exchange with solute scaling: a more efficient version of replica exchange with solute tempering (REST2)", *J. Phys. Chem. B* 115, 9431 (2011). doi:10.1021/jp204407d
- P. Eastman et al., "OpenMM 8: molecular dynamics simulation with machine learning potentials", *J. Phys. Chem. B* 128, 109 (2024). doi:10.1021/acs.jpcb.3c06662
- E. Kierzek et al., "RNA folding nearest neighbor parameters including the modification 1-methyl-pseudouridine", bioRxiv (2026). doi:10.64898/2026.04.09.717343
- Shabangu et al., "Nearest Neighbor Parameters for Estimating the Folding Stability of RNA Including Pseudouridine", preprint (2026). doi:10.64898/2026.05.16.725682
- S. Bottaro et al., "Integrating NMR and simulations reveals motions in the UUCG tetraloop", *Nucleic Acids Res.* 48, 5839 (2020).
- B. G. Levine, J. E. Stone, A. Kohlmeyer, "Fast analysis of molecular dynamics trajectories with graphics processing units: radial distribution function histogramming", *J. Comput. Phys.* 230, 3556 (2011).
