# Texts for the first announcement

These are drafts for the owner of the project. Nobody has sent them. Please change them until they sound like you, because they go out in your name.

## Before you send anything

| Step | Why |
| --- | --- |
| ~~Switch on the website~~ Done on 27 December 2026: https://metareferee.github.io/metareferee/ | Each text below leads people to pages on which they can try something without installing it. |
| Open the four pages for visitors yourself: crush your own cell, squeeze a lattice in space, find a cell, guess the winner | You will be the first one who gets questions. |
| ~~Wait until both first scoreboards hold our own simple methods~~ Done on 27 December 2026: the one for predicted curves holds six methods, and the one for designed cells holds two. Three more follow. | Otherwise, visitors find an empty table. |
| Send the private letters first | The groups whose results we repeated must hear about it from you, and not from a public post. |

## A short post

> Which lattice takes in more energy when it is crushed? The stiffer one, most people would say. We crushed 5,000 random plane cells on the computer, all by the same rules. In pairs of the same weight, the stiffer cell won only 72 times out of 100.
>
> MetaReferee is a free and open referee for such designs. You can draw a lattice, let a small network guess what will happen, and then crush it in your browser. Or draw a wanted curve and find a cell that behaves like it: https://metareferee.github.io/metareferee/
>
> Everything is open: the program, the data, the studies, and a list of our own errors. All results are simulations. If you find something wrong, please tell us.

## A mail to colleagues

> Subject: A free referee for crushing simulations of lattices
>
> Dear colleagues,
>
> many papers now propose cells for architected materials, and most of them test the cells with their own simulation. We asked how much of such a result belongs to the design and how much to the rules of the test. The answer surprised us: if four cells are calculated together instead of one, the absorbed energy of many cells falls by a third or more, although nothing else has changed.
>
> For this reason, we are building MetaReferee, a free program that crushes every design by the same published rules and says how certain the result is. It reads common formats, it can write the same test for Abaqus, LS-DYNA and CalculiX, and two data sets are free to use: 5,000 plane cells and 4,766 lattices in space, all with their curves.
>
> We are looking for people who do one of three things: repeat one of our results with their own solver, send a design that our program treats wrongly, or crush a printed part and share the curve ([this page](https://github.com/MetaReferee/metareferee/tree/main/rounds/printed_1) holds ready files for the printer and a simple plan for the test). The first scoreboards compare only simple methods of our own. No method of another group will appear there before its authors have seen the result and could reply.
>
> The project: https://github.com/MetaReferee/metareferee
>
> With kind regards
> [your name]

## One paragraph for a list of tools

> **MetaReferee** is a free and open referee for mechanical metamaterials (Apache-2.0). It checks whether a design makes sense, tests it on the computer by published rules (stiffness, buckling, crushing, energy, target curves), compares separate programs and says how certain the answer is. It reads strut lists, pictures, voxel tables, surface equations and meshes. It comes with two data sets of 5,000 crushed plane cells and 4,766 crushed lattices in space (CC BY 4.0), with small networks that guess a crushing curve in half a second, and with a website that crushes your own drawing in the browser. All results are simulations.

## Where each number comes from

| Statement | Source |
| --- | --- |
| 5,000 random plane cells by the same rules | [datasets/mr_2d](../datasets/mr_2d) (4,998 have a curve) |
| 4,766 lattices in space | [datasets/mr_truss](../datasets/mr_truss) |
| 72 of 100 pairs | [stiffness_and_crushing](../studies/stiffness_and_crushing): pairs of the same weight, energy up to 40% compression |
| A block of four cells takes in a third less energy or more than a single one, for many cells | [rules_matter](../studies/rules_matter): 34% to 86% less in eleven of 19 cells |
