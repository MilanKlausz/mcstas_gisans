mcstas_gisans : BornAgain GISANS simulation with beam from McStas
----------------------------------------------------------------

This project facilitates the modelling and analysis of GISANS (Grazing
Incidence Small Angle Neutron Scattering) samples after the McStas simulation
of an instrument up until the sample position. It provides scripts and
utilities to simulate neutron scattering experiments and interpret the results.
The main technologies and frameworks used include McStas and BornAgain for 
simulations, with MCPL facilitating the interchange of particles between them,
Python for data processing and visualisation, with Conda for setting up the
environment.

The simulation of a neutron scattering instrument up until the sample is
carried out using a McStas model of the instrument, that ends in an MCPL_output
component to export neutrons in an MCPL file. This MCPL file is then used as a
source of neutrons for the subsequent GISANS simulation of a sample model using
BornAgain through a Python script. The result of this simulation is a
simulated detector image (and corresponding uncertainty) in a Scipp HDF5 file,
that can be converted to Q, plotted, and compared or fitted to measured NeXus
data with the provided tools.

Detailed documentation of installation and usage can be found at:
https://milanklausz.github.io/mcstas_gisans/

# Quick start

```bash
git clone https://github.com/MilanKlausz/mcstas_gisans.git
cd mcstas_gisans
conda env create -f conda.yml      # on macOS, build the BornAgain wheel first: see INSTALL.md
conda activate mcstas_gisans

# simulate the D22 measurement of the paper (silica nanoparticles on silicon) from the included McStas beam
mg_run data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz \
  --instrument d22 --wavelength_selected 6.0 --intensity_factor 0.2107 \
  --model silica_100nm_air --sample_arguments "radius=51;interferenceRange=5;latticeParameter=114" \
  --sample_size_y 0.06 --sample_size_x 0.08 --allow_sample_miss \
  --alpha 0.24 --sample_orientation 2 --instrument_detector_centre_offset 0.290838 -0.016061 \
  --specular specular_simulation --savename paper_sim

# compare it with the measurement
mg_plot --filename paper_sim.h5 --label "D22 simulation" \
  --nxs data/paper/d22_measurement/073174.nxs --nxs_label "D22 measurement" \
  --experiment_time 10800 --background 1.6 --overlay --plot_differences 1 \
  --intensity_min 1 --z_plot_range -0.1 0.3 --y_plot_range -0.3 0.3 --qz_band 0.072 0.102
```

![Simulated and measured D22 GISANS patterns of the paper sample](doc/source/_static/images/quickstart_d22_paper_simulation_vs_measurement.png)

The quickstart of the documentation explains every option of these commands.

# What is new since the paper (version 2.0.0)

- **Fitting sample models to measured data** (`mg_fit`): parameter scans, differential evolution, Nelder-Mead and
  Powell, a local polish of the global result, joint fits of two measurements, and automatic continuation of an
  interrupted fit (documentation: fitting_optimisers).
- **Time-of-flight instruments**: ISIS SANS2D and CSNS VSANS instrument definitions, raw ISIS SANS2D files, and fits
  of wavelength slices (`mg_fit --wavelength_slice`). Not yet validated against measured TOF data (see the known
  issues of the documentation).
- **Large-scale computing**: one simulation spread over several cluster nodes (`--cluster_nodes`,
  `mg_cluster_worker`), and the trial points of a differential-evolution generation simulated together
  (`mg_fit --de_parallel`).

The full list of changes is in [CHANGELOG.md](CHANGELOG.md).

# Third-Party files

This project includes the following third-party files:

- resources/mcstas_models (directory)
  - Contains McStas models and corresponding files from various authors
  - Copyright and attribution:
    - Each file contains its own author information in the header
    - For licensing information, please contact the individual authors of each file

- data/paper/d22_measurement (directory)
  - Contains Nexus data files from a GISANS measurement at the D22 instrument at Institut Laue-Langevin
  - Original source: http://dx.doi.org/10.5291/ILL-DATA.8-02-912
  - Copyright and attribution:
    - Nicolò Paracini; H Boyd; CARDENAS; Christopher J. Garvey; GUTFREUND Philipp; LARSSON Johan; PORCAR Lionel and WOLFF Maximilian. (2021). Effect of membrane curvature on lipid in-plane sorting: A GISANS study of nanoparticle supported lipid bilayers.. Institut Laue-Langevin (ILL) doi:10.5291/ILL-DATA.8-02-912

# Acknowledgements

The CSNS VSANS D3 detector layout (tube positions, module and bank gaps, the right-bank offset) and its default beam centre follow the CSNS VSANS data-reduction scripts of Taisen Zuo (CSNS); the instrument is described in T. Zuo et al., J. Appl. Cryst. 57 (2024) 380.

# Citation

If this simulation framework proved to be useful for your work, we would appreciate it if you would use the following primary reference in your work:

Klausz, M., Glavic, A., Köhler, S., Arnold, T., Paracini, N., Gutfreund, P., Cárdenas, M., Wolff, M., & Nylander, T. (2026). mcstas_gisans : combining ray tracing with the distorted-wave Born approximation using McStas and BornAgain for virtual GISANS experiments. *Journal of Applied Crystallography*, 59(3), 827–836. https://doi.org/10.1107/s160057672600213x