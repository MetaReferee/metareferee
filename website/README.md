# The website

`python website/build.py _site` makes a folder with three plain pages: the start page with a lattice that visitors can squeeze, the scoreboards, and the results of the textbook lattices. Open `_site/index.html` in a browser to look at them.

- Every number comes from a file of this repository. No number is typed in by hand.
- The pages load nothing from other servers and set no cookies.
- The lattice on the start page is one real calculation. `python website/make_film.py honeycomb 0.15 website/film.json` makes it again.
- Score reports of tested methods belong into the folder `results/`, with names that end in `.score.json`. A report about the method of another group is only added after the group has seen it for at least 30 days, see [GOVERNANCE.md](../GOVERNANCE.md).
- The workflow [website.yml](../.github/workflows/website.yml) publishes the pages with GitHub Pages. The owner of the project has to allow this once in the settings of the repository.

The typeface is Archivo by Omnibus-Type, under the [SIL Open Font Licence](archivo-licence.txt).
