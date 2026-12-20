from pathlib import Path

from click.testing import CliRunner
import pandas as pd
from PIL import Image

from ocr_utils_2.spread_defects.cli import main


def test_motion_review_combines_zone_and_frame_matches(tmp_path: Path) -> None:
    motion_dir = tmp_path / "motion"
    motion_dir.mkdir()
    image_path = tmp_path / "spread.jpg"
    Image.new("RGB", (1024, 768), "white").save(image_path)

    # Карта, правило кадра, оба источника, недобор по ореолу, нет оценки ореола.
    cases = [(1, 5.9, 1.2), (0, 6.0, 1.15), (1, 7.0, 1.3), (0, 7.0, 1.14), (0, 7.0, None)]
    frames, zones, scores = [], [], []
    for index, (count, agree, halo) in enumerate(cases, 1):
        key = f"1988/06/IMG_{index:04d}.jpg"
        frames.append(dict(key=key, issue="1988/06", path=str(image_path), zones=count, mid_peak=1.6, frame_rel=1.0))
        scores.append(dict(key=key, agree_peak=agree, mid_at_peak_rel=halo, row=1, col=1))
        if count:
            zones.append(
                dict(
                    key=key,
                    zone=1,
                    mid_peak=1.6,
                    agree_peak=agree,
                    by_midtone=True,
                    by_cepstrum=False,
                    side="L",
                    band="середина",
                    tiles=2,
                    peak_row=1,
                    peak_col=2,
                    x0=512,
                    y0=256,
                    x1=768,
                    y1=512,
                )
            )
    pd.DataFrame(frames).to_csv(motion_dir / "zone_frames.csv", index=False)
    pd.DataFrame(zones).to_csv(motion_dir / "zones.csv", index=False)
    pd.DataFrame(scores).to_csv(motion_dir / "scores.csv", index=False)
    pd.DataFrame({"key": [row["key"] for row in frames], "fold_x": 512}).to_csv(tmp_path / "glyphs.csv", index=False)

    runner = CliRunner()
    args = ["motion-zone-sheets", "--out-root", str(tmp_path), "--jobs", "1"]
    result = runner.invoke(main, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    sheets = motion_dir / "zone_sheets"
    manifest = pd.read_csv(sheets / "candidates.csv").set_index("key")
    assert len(manifest) == 3
    assert manifest.by_zone.to_dict() == {frames[0]["key"]: True, frames[1]["key"]: False, frames[2]["key"]: True}
    assert manifest.by_frame_rule.to_dict() == {frames[0]["key"]: False, frames[1]["key"]: True, frames[2]["key"]: True}
    assert len({name for name in manifest.sheet if (sheets / name).is_file()}) == 3

    # У старых прогонов без зон CSV может быть пустым.
    (motion_dir / "zones.csv").write_text("\n")
    pd.DataFrame(frames).assign(zones=0).to_csv(motion_dir / "zone_frames.csv", index=False)
    result = runner.invoke(main, [*args, "--out-dir", str(tmp_path / "no_zones")], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    manifest = pd.read_csv(tmp_path / "no_zones" / "candidates.csv")
    assert set(manifest.key) == {frames[1]["key"], frames[2]["key"]}
    assert manifest.by_frame_rule.all()
