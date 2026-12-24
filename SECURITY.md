# Security

MetaReferee opens files from strangers, so its readers treat every file as hostile.

- Python pickle files are never opened, because they can run code. The same holds for arrays of Python objects inside NumPy files.
- Equations are read by a small parser of our own that knows only numbers, x, y, z, sin, cos, +, -, * and brackets.
- The size of compressed data is checked before it is unpacked.

**Did you find a file that crashes a reader, fills the memory or runs code?** Please report it privately with the button "Report a vulnerability" on the Security page of this repository. Please do not open a public issue for it. Describe what happens and attach the file. A maintainer will confirm the report, fix the problem, add your file to the tests and thank you by name if you wish.

Only the newest version receives fixes at this early stage.
