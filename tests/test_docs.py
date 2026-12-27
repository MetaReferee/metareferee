"""The examples in the documentation must work as written."""

import json
import pathlib
import re

import pytest
import yaml

import metareferee
from metareferee.core.cards_in import Material, Printer, Recipe, Target, TargetSet
from metareferee.core.design import Design
from metareferee.core.schema import check_schema
from metareferee.tracks import run_track

ROOT = pathlib.Path(__file__).parents[1]
FOLDERS = (
    *("docs", "papers", "project", "studies", "submissions", "verification", "validation", "plugins", "baselines"),
    *("datasets", "training", "examples", "rounds", "website", "src"),
)
PAGES = [*sorted(ROOT.glob("*.md")), *(p for folder in FOLDERS for p in sorted((ROOT / folder).rglob("*.md")))]
KINDS = {
    "design": Design,
    "recipe": Recipe,
    "material": Material,
    "printer": Printer,
    "target": Target,
    "target-set": TargetSet,
}


def blocks(language):
    text = (ROOT / "docs/formats.md").read_text()
    return re.findall(rf"```{language}\n(.*?)```", text, re.S)


@pytest.mark.parametrize("text", blocks("json") + blocks("yaml"))
def test_the_example_files_are_valid(text):
    data = json.loads(text) if text.startswith("{") else yaml.safe_load(text)
    if data["schema"] == "metareferee/predictions/1":
        return check_schema("predictions", data, source="the example")
    thing = KINDS[data["schema"].split("/")[1]].from_dict(data)
    assert thing.name == data["name"]


def test_the_example_recipe_works_with_the_example_design():
    recipe = Recipe.from_dict(yaml.safe_load(blocks("yaml")[0]))
    for text in blocks("json"):
        if json.loads(text)["schema"] != "metareferee/design/1":
            continue
        card, _ = run_track("L", Design.from_dict(json.loads(text)), recipe=recipe)
        assert card.results["highest_MPa"] > 0


def test_the_file_for_citations_names_the_current_version():
    # Zenodo copies this file into its entry, which nobody can change later (project/RELEASE.md)
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert citation["version"] == metareferee.__version__
    assert citation["license"] == "Apache-2.0"
    assert citation["authors"]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_inside_the_project_lead_somewhere(page):
    for link, place in re.findall(r"\]\((?!https?:|mailto:)([^)#]*)#?([^)]*)\)", page.read_text()):
        target = page.parent / link if link else page
        assert target.exists(), f"{page.name} links to {link}, which does not exist"
        if place:
            headings = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
            names = [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings]
            assert place in names, f"{page.name} links to #{place}, but {link} has no such heading"


def test_every_command_in_the_texts_exists():
    """A command with an option that does not exist would frustrate every new user."""
    from metareferee.cli import parser

    known = parser()
    for page in PAGES:
        for block in re.findall(r"```bash\n(.*?)```", page.read_text(), re.S):
            for line in block.splitlines():
                if line.startswith("metareferee "):
                    known.parse_args(line.split("#")[0].split()[1:])


@pytest.mark.parametrize("page", sorted((ROOT / "docs/guides").glob("*.md")), ids=lambda p: p.stem)
def test_the_programs_in_the_guides_run(page, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    names: dict = {"__name__": "guide"}
    for text in re.findall(r"```python\n(.*?)```", page.read_text(), re.S):
        exec(compile(text, page.name, "exec"), names)
    if page.stem == "own-design":
        assert (
            Design.load(tmp_path / "my_lattice.json").name == "my first lattice" and (tmp_path / "known.npz").exists()
        )
    if page.stem == "compare-methods":
        said = capsys.readouterr().out
        assert "tied" in said and "rank 1 to 2" in said and "442" in said
    if page.stem == "add-a-solver":
        from metareferee.engines.interface import Engine
        from metareferee.geometry.library import textbook

        solver = names["RuleOfThumb"]()
        assert isinstance(solver, Engine) and all(c.ok for c in solver.self_test())
        recipe, unit = Recipe.load("stiffness"), Material.load("unit-elastic")
        assert solver.run(textbook("octet", density=0.09), recipe, unit).stiffness_MPa[0, 0] == pytest.approx(0.03)
        assert solver.run(textbook("gyroid", density=0.1), recipe, unit).outcome == "unsupported"
