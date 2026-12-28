---
title: 'MetaReferee: an open, independent referee for mechanical metamaterial designs'
tags:
  - Python
  - mechanical metamaterials
  - lattices
  - finite elements
  - energy absorption
  - benchmark
authors:
  - name: Farooq Azam
    orcid: 0000-0002-3521-7723
    affiliation: 1
affiliations:
  - name: Department of Mechanical Engineering, University College London, United Kingdom
    index: 1
date: draft of 25 December 2026
bibliography: paper.bib
---

# Summary

A mechanical metamaterial gets its properties from its inner shape and not only from the solid that it is made of. Many groups now train computer models that propose such shapes. Each group then tests its own proposals with its own simulation, material and rules, so the published numbers can hardly be compared.

MetaReferee tests such designs under one set of public rules. It reads strut graphs, pixel pictures, voxel arrays, surface equations and triangle meshes. It checks whether a design is connected and can be printed, and then runs virtual tests: stiffness, buckling, crushing with permanent deformation and friction, energy absorption, repeated use, effects of the block size, graded parts, blocked vibrations, and the loss of stiffness through printing flaws. The result is a card that holds the figures, their uncertainty, all settings and all versions, so that anybody can repeat the test.

# Statement of need

Two lattices with the same nodes and the same weight can differ in stiffness by a factor of 29, because their struts run differently. Measures that only compare points or pictures miss such differences. Existing benchmarks for generated metamaterials mainly compare shapes and linear stiffness [@metamatbench], while methods that aim at a complete stress-strain curve [@Bastek2023] each use their own crushing simulation.

The choice of rules is not a detail. In our own study of 19 plane cells, a repeating block of 2 × 2 cells takes in 34% to 86% less energy than a single repeating cell in eleven cases, because rows of cells can lean to different sides. Whoever simulates one cell and whoever simulates a block will therefore rank the same designs differently.

MetaReferee is written for three groups: researchers who train design methods and need a fair score, reviewers who want to check a claimed property, and engineers who need a second opinion about a lattice. In other fields, fixed tasks with a common scoring rule have made progress visible, for example Matbench for predicted material properties [@Dunn2020].

# State of the field

General finite element libraries can solve every single one of these problems, but each user has to choose the mesh, the contact, the loading speed and the stopping rule anew. MetaReferee does not replace these programs. It fixes the choices, records them, and uses other solvers as independent witnesses. The library fedoo [@fedoo] is the second engine for crushing. Because of its licence, it is a separate plug-in that exchanges files with the main program. The same test can also be exported for other solvers.

# Software design

**Designs, recipes and cards.** A design is a small file with a fingerprint that does not depend on the way in which the shape is written down. A recipe fixes every setting of a test and has a version and a fingerprint of its own. A card joins both with the results.

**Two methods for every answer.** Stiffness is calculated with small cubes and, for struts, with beams. Buckling and blocked vibrations use small elements and beams. Plane crushing uses an explicit engine of our own and an implicit engine that was written by others. If the difference exceeds the limit of the recipe, the card says "unresolved" and gives no rank.

**Fast without special hardware.** The crushing engine exists twice: in Warp [@warp], which also runs on graphics cards, and in C, which the compiler of the computer translates at the first use. Tests make sure that both versions agree in every time step up to rounding.

**Files from strangers.** All readers treat a file as hostile. No reader runs code from a file, and sizes are checked before anything is unpacked.

# Quality control

The engines are compared with exact solutions and with classical theory [@Gibson1997], with each other, and with one published experiment on rubber sheets with holes [@Bertoldi2008]. In that experiment, the calculated strain at which the pattern changes lies close to the measured one for all six tests. Every run keeps an account of its energy. This account once exposed a fault in our own engine although the curve looked normal.

We also test the tests: a program plants small errors in the code, one at a time, and counts how many of them are noticed. In the last three random samples, the tests noticed more than nine in ten errors in the calculations. All errors that we found in our own work are listed publicly.

# Research impact

First studies with the software show that small leads in a stiffness ranking often do not survive typical printing flaws, which extends earlier work on imperfect trusses [@Glaesener2023], and that a quick buckling calculation gives a hint which cells need a larger block. (To be extended before submission: use by other groups.)

# Statement on the use of AI

The project was created and directed by the author. AI agents assisted in writing the code, the tests, the documentation and this draft. (To be completed before submission: which people have checked which parts, and who takes responsibility.)

# References
