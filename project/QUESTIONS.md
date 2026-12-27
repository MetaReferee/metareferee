# Questions for the owner

Each question has a suggested answer. Work continues with the suggestion until the owner decides.

## Open: only a person can do this

1. **Who becomes the second maintainer?** The owner agreed that a second person is needed. Suggested answer: a colleague from mechanics or additive manufacturing. A referee needs at least two people who can check each other.
2. **When do the seven letters go out?** The owner sends them after reading and changing them. The first one goes to the authors of the truss catalogue, because they should see our differences before anybody else does.
3. **The page and the settings on GitHub.** The owner agreed. The program that writes this project has no right to change them, so a person has to do it. It takes about ten minutes:
   - create a public repository named `.github` in the organisation, with a file `profile/README.md` that holds [this text](organisation_page.md);
   - give the repository a short description and keywords;
   - switch on "private vulnerability reporting" under Settings → Security;
   - protect the branch `main` with a rule.

4. **When does the website go online?** It is ready and was tried in a real browser. The owner has to allow it once: Settings → Pages → "Build and deployment" → Source → "GitHub Actions". After that, the workflow "website" publishes it. Suggested answer: now.
5. **May tiny overlaps be ignored?** A card says "unresolved" if walls passed through each other. The check counts single points that lie in two walls at once. In one of the cells that we looked at, only two such points were found, where two walls press against each other. No wall had passed through another one. This may concern up to 5 of 310 cells. Suggested answer: ignore spots that are thinner than half an element of the mesh. A rule that becomes milder needs a person's approval, so nothing has been changed.
6. **Which published methods are compared first, and who asks their authors?** The plan wants at least eight methods. Suggested answer: ask the authors of all methods with public programs in one letter, begin with those who agree, and show each group its result at least 30 days before anybody else.
7. **Where can private calculations run?** Everything that runs on GitHub's computers in this public repository can be read by everybody. The comparisons with published shells (R2) and rubber sheets (R4) must stay private at first, so they can only run on a single slow computer now. Suggested answer: a private repository in the same organisation, or a computer with many cores.
8. **Which accounts are opened?** A permanent identifier for the program and the data set needs an account at Zenodo, installation with one command needs one at the Python Package Index, and many people look for data sets on Hugging Face. Suggested answer: Zenodo first.
9. **When does the first round for other solvers open?** [Everything is prepared](../rounds/solvers_1). Suggested answer: after the website is online and the first letters are answered. The [round with printed parts](../rounds/printed_1) is prepared too. It can begin as soon as one laboratory with a printer and a testing machine agrees.
10. **Should the comparison with the truss catalogue stay public?** Its page went online before the rule that authors see a result first was applied to it. Suggested answer: send the letter first, and take the page down until 30 days have passed.

## Answered by the owner on 25 December 2026

| Question | Answer |
| --- | --- |
| Licence of the main package | Apache License 2.0 |
| Names of the authors in `CITATION.cff` | "The MetaReferee contributors" for now. Real names are needed before a paper or a release with a permanent identifier. |
| May the project use the published crushing curves of VideoMetamaterials? | Yes. The workflow [published-curves.yml](../.github/workflows/published-curves.yml) was started on the same day. The authors should see the result at least 30 days before it becomes public in a text. |
| How should the referee treat cells that snap? | A snap is allowed if all fast movement takes less than a tenth of the tested strain. The card names the strains. This is recipe `crush-cell-2d` 0.7. |
| Should the official block become larger than 2 × 2 cells? | Not now, because the card warns about the cells that need more. Before version 1.0 of the recipe, the cells with a warning should be tested in a larger block. |
| Who sends the letters? | The owner |
| May the work go on with Stage 3 and the later stages? | Yes |
