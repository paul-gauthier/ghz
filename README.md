# Superconducting GHZ states beyond 100 qubits without post-selection

You can reproduce the fidelity measurements in Table I from the individual shots we recorded on
`ibm_phoenix`. The same command generates both figures and the rows of all four tables in the paper.

## Running the analysis

The raw shots and compiled circuits are in `jobs.zip` (216 MB) on the
[GitHub release page](https://github.com/paul-gauthier/ghz/releases/tag/v1.0.0)
and in the [Zenodo archive](https://doi.org/10.5281/zenodo.25504461).
If you downloaded `ghz.zip`, unzip it and change into `ghz/`. Put the matching `jobs.zip`
in the directory that contains this README. You'll need [uv](https://docs.astral.sh/uv/)
and, for the figures, LaTeX with `type1cm` and `cm-super`.

    sha256sum -c jobs.zip.sha256
    unzip jobs.zip
    uv run --locked python -m ghz

This takes a few minutes. The last step compares the number macros in `out/numbers.tex` and the
table rows in `out/tables.tex` with the copies in `expected/`. You can find the two figures in
`out/fig1.pdf` and `out/fig2.pdf` and the intermediate results in `out/states.json`.

If you don't have LaTeX, you can still calculate the measurements and check the tables.

    uv run --locked python -m ghz states numbers tables check

Once you have `out/states.json`, you can run individual steps. For example,
`uv run --locked python -m ghz fig2` redraws Figure 2.

## Which shots were used?

[Table II](expected/tables.tex) lists all nine jobs in [the index](data/jobs.json). Six of them
supply the measurements. On November 22 and 23, 2026, we ran the four 100-qubit designs in
Figure 1 along with the 111- and 114-qubit states. Table III gives those results for each day.
For the 111- and 114-qubit rows of Table I, we used the separate November 22 job labeled
“Sizes” in Table II, which also measured the parity oscillation for both states.

On December 12, three measurement jobs covered eight sizes from 56 to 100 qubits. The archive
also includes the phase calibration we ran before the measurements on each of the three days.

We kept each job intact, including circuits we didn't use in the paper. For every design in
Table I and Figure 1, we used every shot. The reader ignores the check bits by default.
The caption of Table III gives a separate comparison for a design with checks. The calculation
in [states.py](ghz/states.py) passes `checks=True` for that comparison, which keeps 79% of the shots.

Each folder under `data/jobs/` takes its name from the IBM job ID. The circuit labels in `job.json`
follow the order of the compiled circuits in `circuits.qpy.gz`. The arrays in `shots.npz` have the
circuit number and register name, so `0000_c1` holds the final readout of the first circuit.
[jobs.py](ghz/jobs.py) describes the bit order and how to undo the readout twirl.

Each job's `vendor.json` contains IBM's calibration report for the first batch of shots.
The report can change between submission and execution, and IBM's date for a particular value
can be several days earlier. [device.json](data/device.json) gives gate lengths and the error
rates and coherence times reported for the whole chip on November 22.

## What the code calculates

[readout.py](ghz/readout.py) and [fidelity.py](ghz/fidelity.py) calculate the readout correction
and the raw and corrected fidelities. [timing.py](ghz/timing.py) reads the circuit schedules, and
[split.py](ghz/split.py) estimates how much of the gain in log fidelity from Figure 1(c)
to 1(d) came from the choice of couplers and how much came from reducing idle time.

The analysis starts with the compiled circuits. It doesn't repeat the design search or the
reference compilation, estimate the spread across compiler runs, or infer the applied phase
rotations from the phase calibrations. The comparison points from other papers are listed in
[fig2.py](ghz/fig2.py).

## Citation

If you use the code or data, please cite the Zenodo archive,
[doi:10.5281/zenodo.25504461](https://doi.org/10.5281/zenodo.25504461), and the paper,
"Superconducting GHZ states beyond 100 qubits without post-selection,"
[arXiv:2612.37127](https://arxiv.org/abs/2612.37127).

## License

The code is licensed under [Apache 2.0](LICENSE) and the data under [CC BY 4.0](LICENSE-DATA).
