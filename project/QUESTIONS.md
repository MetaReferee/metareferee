# Questions for the owner

Each question has a suggested answer. Work continues with the suggestion until the owner decides.

## Open: only a person can do this

1. **Who becomes the second maintainer?** The owner agreed that a second person is needed. Suggested answer: a colleague from mechanics or additive manufacturing. A referee needs at least two people who can check each other.
2. **The letters.** The owner agreed to send them after reading and changing them. The first one goes to the authors of the truss catalogue. When it is sent, the 30 days begin after which our comparison may be shown.
3. **The page and the settings on GitHub.** The owner agreed. The program that writes this project has no right to change them, so a person has to do it. It takes about ten minutes:
   - create a public repository named `.github` in the organisation, with a file `profile/README.md` that holds [this text](organisation_page.md);
   - give the repository a short description, keywords and the address of the website;
   - switch on "private vulnerability reporting" under Settings → Security;
   - protect the branch `main` with a rule.
4. **An account at Zenodo.** The owner agreed that this account comes first. It gives the program and the data sets a permanent identifier. Only a person can open it: sign in at Zenodo with the GitHub account, and switch on this repository there.
5. **A place for private calculations.** The owner agreed to a private repository in the same organisation. The program that writes this project tried to create it on 27 December 2026 and was not allowed to. So a person has to do it: on the page of the organisation, choose "New repository", the name `private-calculations` and the setting "Private", and then give the program access to it. The comparisons with published shells (R2) and rubber sheets (R4) can run there without being seen by everybody. Until then, they run slowly on a single small computer.
6. **Which published methods are compared first, and who asks their authors?** The owner agreed to ask the authors of all methods with public programs in one letter, to begin with those who agree, and to show each group its result at least 30 days before anybody else. The letter still has to be sent.
7. **When does the first round for other solvers open?** [Everything is prepared](../rounds/solvers_1). The owner agreed to open it when the website is online and the first letters are answered. The [round with printed parts](../rounds/printed_1) is prepared too. It can begin as soon as one laboratory with a printer and a testing machine agrees.

## Answered by the owner on 27 December 2026

The owner accepted all suggested answers.

| Question | Answer |
| --- | --- |
| When does the website go online? | Now. The owner has switched it on. |
| May tiny overlaps be ignored? | Yes. Spots that are thinner than half an element of the mesh no longer count as walls that passed through each other. |
| Should the comparison with the truss catalogue stay public? | No. The page was taken down on the same day. It may come back 30 days after its authors have received our letter. |
| Which account is opened first? | Zenodo |
| Where can private calculations run? | In a private repository of the same organisation |
| Which published methods are compared first? | Those whose authors agree after one common letter |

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
