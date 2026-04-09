# LVR Theorem

**Topological Fingerprints of Crystallographic Root Systems**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: In Development](https://img.shields.io/badge/Status-In%20Development-orange.svg)]()

## Overview

This repository contains computational exploration of persistent homology applied to the classification and topological analysis of crystallographic root systems. The work applies Vietoris-Rips persistent homology to all irreducible crystallographic root systems, computing topological invariants including Betti numbers, persistence diagrams, and failure-mode classifications.

### Status Note

**This work represents an ongoing investigation.** The original formulation has been revised following independent verification; current results reflect corrected multiplicity formulas and updated topological invariants. The work is presented as a computational exploration and systematic verification, not as a completed theorem.

## Methodology

The project applies persistent homology to crystallographic root systems through the following pipeline:

1. **Root System Generation** — Construction of all irreducible crystallographic root systems (A, B, C, D, E, F, G, H types) as finite metric spaces
2. **Vietoris-Rips Filtration** — Construction of the Vietoris-Rips complex across a range of radii, filtered by pairwise distances
3. **GF(2) Boundary Matrix Reduction** — Computation of homology via boundary matrix reduction over the binary field
4. **Persistence Diagrams** — Extraction of birth-death pairs for each topological feature (0-dimensional and 1-dimensional cycles)
5. **Betti Number Computation** — Counting of cycle multiplicities and comparison with predicted formulas
6. **Noise Robustness Analysis** — Monte Carlo perturbation studies to assess topological stability

## Root Systems Covered

This computational study systematically examines:

- **Simply-laced:** A₂, A₃, A₄, D₄, E₆, E₇, E₈
- **Non-simply-laced:** B₂, B₃, B₄, C₂, C₃, C₄, F₄, G₂
- **Non-crystallographic (comparison):** H₃, H₄

## Figures

All analysis is accompanied by publication-quality visualizations:

- **Fig 1** — Persistence ratio analysis across root system types
- **Fig 2** — Vietoris-Rips filtration on G₂ with annotated birth-death structure
- **Fig 3** — Multiplicity formula verification: β₁ values vs. predicted formulas
- **Fig 4** — Noise robustness: A₂ vs. square lattice perturbation tolerance
- **Fig 5** — Persistence barcodes: comparative visualization of H₁ feature lifetimes
- **Fig 6** — Failure modes: root systems deviating from the conjectured universal ratio

Figures are located in the `figures/` directory as high-resolution PNG files.

## Installation

### Requirements

- Python 3.9 or later
- NumPy
- Matplotlib

### Setup

```bash
# Clone the repository
git clone https://github.com/username/lvr-theorem.git
cd lvr-theorem

# Install dependencies
pip install -r requirements.txt

# Run the full verification suite
python cdt_root_persistence.py

# Generate publication figures
python cdt_root_persistence.py --figures
```

## Usage

The main script `cdt_root_persistence.py` provides:

```python
# Import the module
from cdt_root_persistence import construct_An, vietoris_rips_persistence, compute_betti_numbers

# Construct a root system (example: A_3)
roots_A3 = construct_An(3)

# Compute persistent homology
diagram = vietoris_rips_persistence(roots_A3)

# Extract Betti numbers
betti_1 = compute_betti_numbers(diagram, dim=1)
```

For a complete verification run:

```bash
python cdt_root_persistence.py --verify
```

## Key Results (In Development)

1. **Classification Theorem (under investigation):** The pairwise distance multiset of a normalized crystallographic root system provides a complete topological invariant.

2. **Corrected Persistence Formulas (proposed):** 
   - For A_n: β₁ = n² − n − 1
   - For B_n: β₁ = 2(n−1)² − 1
   - Other root systems exhibit distinct persistence structures not captured by a universal formula

3. **Hexagonal Persistence Optimality (under investigation):** Among rank-2 crystallographic lattices, the hexagonal (A₂/G₂) system exhibits maximal H₁ persistence under the crystallographic restriction, conferring 76.7% greater noise robustness than square lattices.

4. **Failure Mode Taxonomy (documented):** Systematic analysis of why specific root systems deviate from conjectured universal behaviors, with classification by structural cause.

## Code Structure

```
lvr-theorem/
├── cdt_root_persistence.py    # Main computational implementation
├── figures/                    # Publication-quality PNG output
│   ├── fig1_persistence_ratio.png
│   ├── fig2_G2_filtration.png
│   ├── fig3_multiplicity.png
│   ├── fig4_noise_robustness.png
│   ├── fig5_barcodes.png
│   └── fig6_failure_modes.png
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
├── README.md                   # This file
└── CITATION.cff               # Citation metadata
```

## Computational Verification

All results are verified through self-contained Python computation with no external dependencies beyond NumPy and Matplotlib. The implementation includes:

- GF(2) linear algebra routines for boundary matrix reduction
- Complete root system constructors for all irreducible crystallographic types
- Vietoris-Rips filtration with efficient distance computation
- Multiplicity formula verification with numerical error bounds
- Monte Carlo noise robustness analysis with confidence intervals

## Citation

If you use this work in your research, please cite:

```bibtex
@article{Stevens2026LVR,
  author    = {Stevens, Aaron A.},
  title     = {Topological Fingerprints of Crystallographic Root Systems: 
              Classification, Persistence Multiplicities, and Computational Exploration},
  journal   = {Preprint},
  year      = {2026},
  note      = {Manuscript in preparation; pre-print version available at 
              \url{https://github.com/username/lvr-theorem}}
}
```

**Note:** This work represents an ongoing computational investigation. A peer-reviewed manuscript is in preparation. Citations should reference this GitHub repository until publication.

## Related Work

This project is part of the broader research initiative at [Chaos Driven Technologies](https://chaosdriven.tech) on topological data analysis applied to fundamental mathematical structures.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Author

**Aaron A. Stevens**  
Chaos Driven Technologies  
contact@chaosdriven.tech

## Contributing

This is currently a single-author research project. For questions or collaboration inquiries, please contact the author.

## References

Key references include:

- Humphreys, J. E. (1990). *Reflection Groups and Coxeter Groups.* Cambridge University Press.
- Edelsbrunner, H., & Harer, J. (2010). *Computational Topology: An Introduction.* American Mathematical Society.
- Zomorodian, A., & Carlsson, G. (2005). Computing persistent homology. *Discrete & Computational Geometry*, 33(2), 249-274.
- Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007). Stability of persistence diagrams. *Discrete & Computational Geometry*, 37(1), 103-120.

---

For more information, visit [chaosdriven.tech](https://chaosdriven.tech)
