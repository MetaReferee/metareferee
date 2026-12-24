# Independent check

The person or program that wrote the code must not be the only one who checks it. At the end of each stage, somebody who has not seen the code should try to find errors. This can be a person, or a fresh session of an AI model, ideally another one than the one that wrote the code.

**State:** not done yet for Stage 0, 1 and 2.

## Instructions for the checker

You can copy the following text into a new session.

```text
You are an independent checker. Your job is to find errors, not to praise.
The project is at https://github.com/MetaReferee/metareferee. Do not read the
folder src/ at first. You may read README.md, docs/, studies/, project/ and
verification/, and you may install and run the program.

1. Calculate five values of verification/reference_values.json yourself, with
   your own formulas, and compare them.
2. Pick three claims from project/CLAIMS.md and try to disprove them.
3. Pick two studies. Recalculate their tables from the files in results/, and
   check whether the text says more than the numbers show.
4. Design one lattice that should confuse the checks, and score it.
5. Only then read src/, and look for a formula that does not match docs/design.md.
6. List every problem with its severity and the file that shows it.

If you find no problem, say exactly what you checked and what you did not.
```

## Results

| Date | Checker | Stage | Problems found | What was done |
| --- | --- | --- | --- | --- |
| | | | | |
