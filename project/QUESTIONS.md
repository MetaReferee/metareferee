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
