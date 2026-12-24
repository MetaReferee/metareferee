# Taking part

Thank you for looking at this page. You can help without writing code.

## The most useful things that you can do

1. **Report a result that looks wrong.** Attach the design file and the card. A referee that is wrong once loses its trust, so these reports come first.
2. **Report a text that you did not understand.** Everything here should be clear to a student who has never run a simulation.
3. **Compare with your own solver.** Run one of the reference cases in Abaqus, LS-DYNA, Ansys, COMSOL, CalculiX or your own code, and tell us both numbers.
4. **Share measured curves.** Compression tests of printed lattices are rare. Please state the licence, the printer, the material, the sample size and the number of samples.

## Changing the code

1. Open an issue first if the change is larger than a small fix. This saves you work that might not fit.
2. Install the tools and run the checks:

   ```bash
   pip install -e ".[dev]"
   ruff format .        # puts the code into one common form
   ruff check .         # finds common mistakes
   mypy                 # checks the types
   pytest               # runs all tests
   ```

3. Write the test before the code. For physics, compare with an exact answer or with a second method, and name the source of the expected number.
4. Explain each formula in a comment, with its source.
5. Never make a test pass by allowing a larger error. A changed limit needs a reason in `project/DECISIONS.md` and the approval of a maintainer.
6. Do not copy code from projects under the GPL into `src/`. Solvers with that licence are only used as separate programs, through files.

By contributing, you agree that your contribution is published under the licence of the folder that you change.

## Adding a solver or a track

`src/metareferee/engines/interface.py` shows the three functions that a solver needs. A new track starts as a written proposal in an issue, which stays open for comments for at least 30 days.
