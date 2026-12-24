# Open questions for the owner

Each question has a suggested answer. Work continues with the suggestion until the owner decides.

1. **Is the Apache License 2.0 right for the main package?** Suggested answer: yes. It allows everybody to use the code, also in companies, and protects the project against patent claims from contributors.
2. **Which names should appear as authors in `CITATION.cff`?** Suggested answer: "The MetaReferee contributors" for now. Real names are needed before a paper or a release with a permanent identifier.
3. **Who becomes the second maintainer?** Suggested answer: a colleague from mechanics or additive manufacturing. A referee needs at least two people who can check each other.
4. **May the project use the published crushing curves of VideoMetamaterials?** The licence (CC BY 4.0) allows it. The open point is the download of 9.9 GB from the archive of ETH Zurich, which this development computer cannot reach. Suggested answer: download it on another computer, or ask the authors for a small sample.
5. **How should the referee treat cells that snap?** Some cells jump to a new shape at a certain strain, like a bent ruler that flips over. Just after the jump, the stress depends on the speed of the test. The present limit (energy of motion at most 1% of the stored energy) therefore refuses every such cell. Suggested answer: allow the jump if it takes less than a tenth of the tested strain, and print the strain of the jump on the card. This would loosen a limit, so the decision is yours.
