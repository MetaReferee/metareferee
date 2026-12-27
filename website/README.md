# The website

`python website/build.py _site` makes a folder with seven plain pages:

| Page | What it shows |
| --- | --- |
| `index.html` | The start page with a lattice that visitors can squeeze |
| `own.html` | Visitors draw a cell, and the crushing engine runs inside their browser |
| `space.html` | Visitors turn a lattice in space and squeeze it. The shapes come from one official test of each lattice |
| `find.html` | Visitors draw a wanted curve, and the page finds the cell of the data set MR-2D that comes closest |
| `guess.html` | A game: which of two cells with the same weight takes in more energy? |
| `scoreboards.html` | The results of tested methods |
| `lattices.html` | The results of the textbook lattices |

Open `_site/index.html` in a browser to look at them. The page `own.html` needs more: Python for browsers and our engine, about 30 MB. `python website/browser_files.py _site/python` collects these files, and then the pages must come from a web server, for example `python -m http.server -d _site`.

- Every number comes from a file of this repository. No number is typed in by hand.
- The pages load nothing from other servers and set no cookies.
- The lattice on the start page is one real calculation. `python website/make_film.py honeycomb 0.15 website/film.json` makes it again. The films of the game come from `make_game.py`, the collection of cells for comparison from `make_collection.py`, the cells of the page `find.html` from `make_cells.py`, and the lattices in space from `make_space.py`.
- The page `own.html` runs the same Python and C code as the command line. [in_browser.py](in_browser.py) holds the part that belongs to this page. The workflow opens the page in a real browser and crushes two cells before it publishes anything.
- Score reports of tested methods belong into the folder `results/`, with names that end in `.score.json`. A report about the method of another group is only added after the group has seen it for at least 30 days, see [GOVERNANCE.md](../GOVERNANCE.md).
- The workflow [website.yml](../.github/workflows/website.yml) publishes the pages at https://metareferee.github.io/metareferee/. It starts by itself when a file of the website, a score or the program changes on the main branch, and it can be started by hand.

The typeface is Archivo by Omnibus-Type, under the [SIL Open Font Licence](archivo-licence.txt).
