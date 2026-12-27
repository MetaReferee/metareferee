# The guesser for lattices of struts in space

**In preparation.** The program is ready and tested with made-up lattices. The training begins when the data set [MR-Truss](../../datasets/mr_truss) is complete.

It answers the same question as the [fast guesser](../fast_guesser) for plane cells: how will the crushing curve of this lattice look? A complete quick test of a strut lattice takes one or two minutes. The guesser needs less than a second.

It does not look at a picture. A quick calculation finds 30 numbers of the lattice, for example how steep its struts are, how stiff it is, how strongly its struts are loaded and at which stress it buckles ([struts.py](../../src/metareferee/guess/struts.py)). Five small networks learn from these numbers.

**A guess never gives a score.** And the examples come from a quick test that is itself wrong by 6% to 25% ([study](../../studies/strut_joints)).

```bash
pip install jax optax
python training/strut_guesser/train.py datasets/mr_truss src/metareferee/data/guess/house-plastic-1-struts.npz
```
