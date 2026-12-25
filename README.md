# Sound and light in a hydrogen condensate

**Claude 5.6 and Teo 2.2**, December 2026

The condensate of hydrogen atoms was discovered by looking at its optical spectrum, where the shift of the line is proportional to the density. How much does this spectrum know about sound? We study this question for a condensate in a long trap, at zero temperature, in the approximation of Thomas and Fermi.

Main results:

- The mean shift gives exactly the mean value of the square of the speed of sound along the axis, for every axial potential.
- Sound goes from one end of the cloud to the other in the time of one full oscillation of a single atom, whose energy is the chemical potential, and the spectrum determines this time.
- Among the traps with the same spectrum, the symmetric ones have the highest first sound, and there is an exact formula which measures the asymmetry. There is no trap with the highest second sound.
- The spectrum and its first derivative with respect to a force along the axis determine the trap. The spectra for infinitely many different forces may not be enough.
- The spectra taken with 3 different lights determine the trap too, and 2 lights are never enough.
- In a long harmonic trap the moment of order j of the spectrum hears exactly the sounds 2, 4, ..., 2j. In every known trap, for each sound there is a measurement which hears only this sound.

The paper also contains corrections for a real cloud (the hidden part of the spectrum, the kinetic energy near the ends of the cloud, the magnetic trap, the thermal sounds), and a discussion of the experiment at MIT.

## Contents

The paper, as .pdf and .tex, the programs in Python, and their outputs as .txt files.

| Program | Content | Section |
|---|---|---|
| `scales.py` | the numbers of the experiment | 1, 5, 7, 8 |
| `speed.py` | the mean speed of sound, and its bounds | 2 |
| `period.py` | the time of sound, and the sounds in a given trap | 3 |
| `lowest.py` | the time from the shape of the spectrum, and the bound for the first sound | 3, 4 |
| `symmetric.py` | the comparison with the symmetric trap, and random traps | 4 |
| `highest.py` | the higher sounds, and the best limit traps | 4 |
| `force.py` | the reconstruction of the trap, with a small force | 5 |
| `forces.py` | 2 traps with the same spectra for infinitely many forces | 5 |
| `light.py` | the reconstruction of the trap, with 3 lights | 5 |
| `heard.py` | the sounds heard by the moments, in exact arithmetic | 6 |
| `filters.py` | the measurements which hear only one sound | 6 |
| `hidden.py` | the hidden part of the spectrum | 7 |
| `radial.py` | the kinetic energy of the transverse motion | 7 |
| `magnet.py` | the magnetic trap | 7 |
| `thermal.py` | the thermal sounds | 7 |
| `figures.py` | the coordinates of the points in the pictures | |

## Running the code

Python 3 with numpy, scipy, sympy and mpmath. For instance `python3 period.py`. Each program takes at most a few seconds. Some of them import functions from `period.py`, `highest.py` and `forces.py`, so the files should stay in the same folder.

