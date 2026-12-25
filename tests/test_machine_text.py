"""Pages of uncorrected recogniser output are not ground truth.

Found 16.12.2026: all 15 pages of the Rats- und Richtebücher checked against the
image were the raw output of a Transkribus model, and 4,125 of the 12,301 pages of
the German evaluation pool were last saved in the minute the model wrote them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from atr_training.contracts import DatasetSpec
from atr_training.pagexml import recognition
from atr_training.preflight import PreflightError
from atr_training.prepare import materialize

RUN = ("prov=READ-COOP:name=PyLaia@TranskribusPlatform:version=2.6.0:model_id=42143:"
       "lm=provided:date=26_10_2023_17:14")
LAYOUT = ("prov=University of Rostock/Institute of Mathematics/CITlab|PLANET AI GmbH/"
          "Tobias Gruening/x@planet-ai.de:name=/net_tf/LA73_249_0mod360.pb:"
          "de.uros.citlab.segmentation.CITlab_LA_ML:v=2.6.7")


def page(creator: str, changed: str, text: str = "Claus Keller") -> str:
    return (f'<PcGts xmlns="http://x/2013-07-15"><Metadata><Creator>{creator}</Creator>'
            f'<Created>2022-03-04T14:12:29.121+01:00</Created><LastChange>{changed}'
            '</LastChange></Metadata><Page imageFilename="o.jpg" imageWidth="900" '
            'imageHeight="900"><TextRegion id="r"><TextLine id="l"><Coords '
            f'points="0,0 300,0 300,40 0,40"/><TextEquiv><Unicode>{text}</Unicode>'
            '</TextEquiv></TextLine></TextRegion></Page></PcGts>')


RAW = page(RUN, "2023-10-26T17:14:25.243Z")
EDITED = page(RUN, "2023-10-27T09:02:00.000+02:00")
UNKNOWN = page(LAYOUT, "2022-03-04T14:12:29.121+01:00")


def rows(*xmls: str):
    for i, xml in enumerate(xmls):
        yield {"image": {"bytes": b"\xff\xd8%d" % i, "path": f"{i}.jpg"},
               "xml_content": xml, "filename": f"p_{i}.jpg", "project_name": "P"}


def test_saved_in_the_minute_of_the_run_is_untouched():
    found = recognition(RAW)
    assert found.untouched and found.model == "PyLaia@TranskribusPlatform 42143"


@pytest.mark.parametrize("changed", ["2023-10-26T17:14:55.226+02:00", "2023-10-26T17:15:40Z"])
def test_the_offset_is_a_label_not_a_shift(changed):
    """Both exports write the platform's wall clock; applying +02:00 would make
    every page of the newer ones look edited two hours later."""
    assert recognition(page(RUN, changed)).untouched


def test_a_later_save_means_somebody_was_there():
    assert not recognition(EDITED).untouched


@pytest.mark.parametrize("xml", [
    UNKNOWN, page("Transkribus", "2023-10-26T17:14:25Z"), page(RUN, "gestern"),
    page(RUN.replace("26_10", "99_99"), "2023-10-26T17:14:25Z"), "<PcGts/>"])
def test_no_note_is_not_known_rather_than_clean(xml):
    assert recognition(xml) is None


def test_the_last_run_counts():
    earlier = RUN.replace("26_10_2023_17:14", "01_02_2022_08:00").replace("42143", "1")
    assert recognition(page(f"{earlier}\n{RUN}", "2023-10-26T17:14:25Z")).model.endswith("42143")


def test_materialize_leaves_them_out_and_counts_them(tmp_path):
    out = materialize(rows(RAW, EDITED, UNKNOWN, RAW), tmp_path, free_gb=lambda _: 999)
    assert out.pages_written == 2 and out.machine_pages == 2
    # They consumed an index, so they belong to `skipped`: eval_subset.source_spans
    # attributes pages to their dataset by written + skipped.
    assert out.pages_skipped == 2
    assert [p.name[:6] for p in out.xml_paths] == ["000001", "000002"]
    assert "2 pages of uncorrected recogniser output" in out.summary


def test_asking_for_them_keeps_and_still_counts_them(tmp_path):
    out = materialize(rows(RAW, EDITED), tmp_path, free_gb=lambda _: 999,
                      allow_machine_text=True)
    assert (out.pages_written, out.machine_pages, out.pages_skipped) == (2, 1, 0)


def test_an_empty_page_is_empty_not_machine_text(tmp_path):
    out = materialize(rows(page(RUN, "2023-10-26T17:14:25Z", text=""), EDITED), tmp_path,
                      free_gb=lambda _: 999)
    assert (out.machine_pages, out.pages_skipped) == (0, 1)


def test_a_selection_of_nothing_else_says_why(tmp_path):
    with pytest.raises(PreflightError, match="2 page.s. hold uncorrected recogniser output"):
        materialize(rows(RAW, RAW), tmp_path, free_gb=lambda _: 999)
    assert materialize(rows(RAW), tmp_path, free_gb=lambda _: 999,
                       allow_empty=True).pages_written == 0


def test_the_opt_in_never_reaches_a_validation_side():
    with pytest.raises(ValueError, match="eval_projects"):
        DatasetSpec(hf_repo="a/b", train_projects=["P"], allow_machine_text=True)
    with pytest.raises(ValueError, match="granularity"):
        DatasetSpec(hf_repo="a/b", train_projects=["P"], eval_projects=["Q"],
                    allow_machine_text=True, granularity="line")
    assert DatasetSpec(hf_repo="a/b", train_projects=["P"], eval_projects=["Q"],
                       allow_machine_text=True).allow_machine_text


def test_the_script_cleans_a_list_without_touching_it(tmp_path):
    for name, xml in (("0_1_a", RAW), ("1_1_b", EDITED), ("2_2_c", UNKNOWN)):
        (tmp_path / f"{name}.xml").write_text(xml, encoding="utf-8")
    lst = tmp_path / "pages_val.lst"
    lst.write_text("".join(f"{tmp_path}/{n}.xml\n" for n in ("0_1_a", "1_1_b", "2_2_c")))
    before = lst.read_text()
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_gt_provenance.py"
    done = subprocess.run([sys.executable, str(script), str(lst), "--out", str(tmp_path / "o")],
                          capture_output=True, text=True, check=True)
    assert "1 of 3" in done.stdout
    assert (tmp_path / "o" / "pages_val.lst").read_text().splitlines() == before.splitlines()[1:]
    assert lst.read_text() == before
    record = json.loads((tmp_path / "o" / "pages_val.provenance.json").read_text())
    assert (record["pages"], record["untouched"], record["edited"], record["unknown"]) == (3, 1, 1, 1)
    assert record["dropped"] == [f"{tmp_path}/0_1_a.xml"]
