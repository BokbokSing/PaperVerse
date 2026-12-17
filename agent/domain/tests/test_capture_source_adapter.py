from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from src.lowpoly_paper.capture_source_adapter import (
    adapt_capture_sources,
    apply_repaired_generation_pose_contract,
    evaluate_adapted_source_evidence,
    generate_text_capture_sources,
    regenerate_mismatched_views,
    regenerate_mismatched_text_views,
)
from src.lowpoly_paper.api_client import ApiError


def _write_image(path: Path, color: str) -> None:
    Image.new("RGB", (512, 512), color).save(path)


def _png_bytes(color: str = "green") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_three_real_images_are_preserved_without_generation(tmp_path: Path) -> None:
    sources = [tmp_path / f"view-{index}.png" for index in range(3)]
    for index, source in enumerate(sources):
        _write_image(source, ("red", "green", "blue")[index])

    def unexpected_editor(_: str, __: bytes, ___: bytes) -> bytes:
        raise AssertionError("three real images must not invoke image generation")

    result = adapt_capture_sources(
        sources,
        output_dir=tmp_path / "adapted",
        image_editor=unexpected_editor,
    )

    assert result["status"] == "prepared"
    assert result["mode"] == "real_multiview_images"
    assert result["prepared_paths"] == [str(path.resolve()) for path in sources]
    assert result["generated_view_count"] == 0


def test_single_image_generates_labelled_source_conditioned_candidates(tmp_path: Path) -> None:
    source = tmp_path / "front.png"
    _write_image(source, "yellow")
    prompts: list[str] = []

    def editor(prompt: str, image: bytes, mask: bytes) -> bytes:
        prompts.append(prompt)
        assert image.startswith(b"\x89PNG")
        assert mask.startswith(b"\x89PNG")
        return _png_bytes()

    result = adapt_capture_sources(
        [source],
        output_dir=tmp_path / "adapted",
        image_editor=editor,
    )

    assert result["status"] == "prepared"
    assert result["mode"] == "source_conditioned_generated_views"
    assert len(result["prepared_paths"]) == 4
    assert result["generated_view_count"] == 3
    assert all(item["source_observed"] is False for item in result["generated_views"])
    assert all("exact same single physical subject" in prompt for prompt in prompts)
    assert result["claims"]["can_claim_generated_views_are_source_observed"] is False


def test_single_image_keeps_a_valid_triplet_when_an_optional_view_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "front.png"
    _write_image(source, "yellow")
    calls = 0

    def editor(_: str, __: bytes, ___: bytes) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("provider safety rejection")
        return _png_bytes()

    result = adapt_capture_sources(
        [source],
        output_dir=tmp_path / "adapted",
        image_editor=editor,
    )

    assert result["status"] == "prepared"
    assert len(result["prepared_paths"]) == 3
    assert result["generated_view_count"] == 2
    assert result["generation_failures"] == [{
        "requested_role": "right three-quarter",
        "error": "RuntimeError: provider safety rejection",
    }]


def test_source_conditioned_pose_repair_uses_uploaded_image_as_identity_anchor(tmp_path: Path) -> None:
    source = (tmp_path / "uploaded.png").resolve()
    mismatched = (tmp_path / "generated_right.png").resolve()
    _write_image(source, "red")
    _write_image(mismatched, "blue")
    adaptation = {
        "status": "failed",
        "mode": "source_conditioned_generated_views",
        "source_paths": [str(source)],
        "prepared_paths": [str(source), str(mismatched)],
        "generated_view_count": 1,
        "generated_views": [{
            "path": str(mismatched), "requested_role": "right three-quarter", "source_observed": False,
        }],
        "generated_view_evidence": [{"path": str(mismatched), "requested_role_matched": False}],
    }
    observed: dict[str, bytes | str] = {}

    def editor(prompt: str, image: bytes, mask: bytes) -> bytes:
        observed.update(prompt=prompt, image=image, mask=mask)
        return _png_bytes("green")

    repaired = regenerate_mismatched_views(
        adaptation, output_dir=tmp_path / "repair", image_editor=editor,
    )

    with Image.open(io.BytesIO(bytes(observed["image"]))) as reference:
        assert reference.convert("RGB").getpixel((512, 512)) == (255, 0, 0)
    assert "uploaded source image" in str(observed["prompt"])
    assert repaired["prepared_paths"][0] == str(source)
    assert repaired["generated_views"][0]["provenance"] == "configured_source_conditioned_pose_repair"
    assert repaired["generated_views"][0]["identity_reference_path"] == str(source)


def test_video_routes_real_extracted_frames_without_generation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = tmp_path / "capture.mov"
    video.write_bytes(b"real-video-placeholder")
    extracted = [tmp_path / f"frame-{index}.png" for index in range(4)]
    for index, frame in enumerate(extracted):
        _write_image(frame, ("red", "green", "blue", "yellow")[index])

    monkeypatch.setattr(
        "src.lowpoly_paper.capture_source_adapter._extract_video_keyframes",
        lambda *_args, **_kwargs: extracted,
    )

    def unexpected_editor(_: str, __: bytes, ___: bytes) -> bytes:
        raise AssertionError("decoded video frames must remain real evidence")

    result = adapt_capture_sources(
        [video],
        output_dir=tmp_path / "adapted",
        image_editor=unexpected_editor,
    )

    assert result["mode"] == "real_video_keyframes"
    assert result["prepared_paths"] == [str(path) for path in extracted]
    assert result["extracted_real_frame_count"] == 4
    assert result["generated_view_count"] == 0


def test_text_prompt_generates_four_inferred_views_with_provenance(tmp_path: Path) -> None:
    generated_prompts: list[str] = []
    edited_prompts: list[str] = []
    progress_events: list[dict] = []

    def generator(prompt: str) -> bytes:
        generated_prompts.append(prompt)
        return _png_bytes("yellow")

    def editor(prompt: str, _: bytes, __: bytes) -> bytes:
        edited_prompts.append(prompt)
        return _png_bytes("green")

    result = generate_text_capture_sources(
        "a yellow character with two eyes, two arms, and a top handle",
        output_dir=tmp_path / "text-adapted",
        image_generator=generator,
        image_editor=editor,
        progress_callback=progress_events.append,
    )

    assert result["status"] == "prepared"
    assert result["mode"] == "text_conditioned_generated_views"
    assert result["real_image_count"] == 0
    assert result["generated_view_count"] == 4
    assert len(result["prepared_paths"]) == 4
    assert all(item["source_observed"] is False for item in result["generated_views"])
    assert len(generated_prompts) == 1
    assert len(edited_prompts) == 3
    assert "two eyes" in generated_prompts[0]
    assert [event["completed"] for event in progress_events] == [1, 2, 3, 4]


def test_text_generation_separates_subject_from_deliverable_language(tmp_path: Path) -> None:
    prompts: list[str] = []

    result = generate_text_capture_sources(
        '制作一个黄色低多边形梨纸模，保留果梗，生成可打印展开图与组装说明。',
        output_dir=tmp_path / 'subject-only',
        image_generator=lambda prompt: prompts.append(prompt) or _png_bytes('yellow'),
        image_editor=lambda prompt, *_: prompts.append(prompt) or _png_bytes('green'),
    )

    assert result['source_prompt'].endswith('组装说明。')
    assert result['generation_subject_prompt'] == '制作一个黄色低多边形梨纸模，保留果梗'
    assert '展开图' not in prompts[0]
    assert 'instruction sheet' in prompts[0]
    assert 'exactly 180 degrees behind' in prompts[2]


def test_text_views_retry_transient_image_provider_saturation(tmp_path: Path, monkeypatch) -> None:
    edit_calls = 0
    sleeps: list[float] = []

    def editor(_: str, __: bytes, ___: bytes) -> bytes:
        nonlocal edit_calls
        edit_calls += 1
        if edit_calls <= 2:
            raise ApiError('Image edit API HTTP 429: upstream load is saturated')
        return _png_bytes('green')

    monkeypatch.setattr('src.lowpoly_paper.capture_source_adapter.time.sleep', sleeps.append)
    result = generate_text_capture_sources(
        'a yellow pear with a stem',
        output_dir=tmp_path / 'retry-adapted',
        image_generator=lambda _: _png_bytes('yellow'),
        image_editor=editor,
    )

    assert result['generated_view_count'] == 4
    assert edit_calls == 5
    assert sleeps == [10.0, 20.0]


def test_pose_repair_retries_raw_read_timeout_for_only_mismatched_view(tmp_path: Path, monkeypatch) -> None:
    front = (tmp_path / "front.png").resolve()
    back = (tmp_path / "back.png").resolve()
    _write_image(front, "red")
    _write_image(back, "red")
    adaptation = {
        "status": "failed", "mode": "text_conditioned_generated_views",
        "source_prompt": "a red apple", "generation_subject_prompt": "a red apple",
        "prepared_paths": [str(front), str(back)], "generated_view_count": 2,
        "generated_views": [
            {"path": str(front), "requested_role": "front", "source_observed": False},
            {"path": str(back), "requested_role": "back", "source_observed": False},
        ],
        "generated_view_evidence": [
            {"path": str(front), "requested_role_matched": True},
            {"path": str(back), "requested_role_matched": False},
        ],
    }
    calls = 0
    sleeps: list[float] = []
    progress: list[dict] = []

    def generator(_: str) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("The read operation timed out")
        return _png_bytes("red")

    monkeypatch.setattr('src.lowpoly_paper.capture_source_adapter.time.sleep', sleeps.append)
    repaired = regenerate_mismatched_text_views(
        adaptation, output_dir=tmp_path / "repair", image_generator=generator,
        progress_callback=progress.append,
    )

    assert calls == 2
    assert sleeps == [10.0]
    assert repaired["prepared_paths"][0] == str(front)
    assert repaired["prepared_paths"][1] != str(back)
    assert "automatic retry 1/3" in progress[0]["message"]


def test_generated_views_require_independent_pose_identity_evidence(tmp_path: Path) -> None:
    generated = (tmp_path / "generated.png").resolve()
    adaptation = {
        "status": "prepared",
        "generated_view_count": 1,
        "generated_views": [{"path": str(generated), "source_observed": False}],
        "claims": {},
    }
    ingest = {"images": [{"capture_id": "generated-1", "source": str(generated)}]}
    pose = {
        "status": "passed",
        "metrics": {"angular_coverage_degrees": 180.0},
        "views": [{
            "capture_id": "generated-1",
            "identity_consistency": 0.91,
            "subject_completeness": 0.88,
            "pose_confidence": 0.83,
            "coarse_view": "back",
        }],
    }

    result = evaluate_adapted_source_evidence(adaptation, ingest, pose)

    assert result["status"] == "passed"
    assert result["claims"]["can_claim_generated_views_passed_pose_identity_gate"] is True
    assert result["claims"]["can_claim_generated_views_are_source_observed"] is False


def test_generated_view_identity_drift_fails_closed(tmp_path: Path) -> None:
    generated = (tmp_path / "generated.png").resolve()
    adaptation = {
        "status": "prepared",
        "generated_view_count": 1,
        "generated_views": [{"path": str(generated), "source_observed": False}],
        "claims": {},
    }
    ingest = {"images": [{"capture_id": "generated-1", "source": str(generated)}]}
    pose = {
        "status": "passed",
        "metrics": {"angular_coverage_degrees": 180.0},
        "views": [{
            "capture_id": "generated-1",
            "identity_consistency": 0.51,
            "subject_completeness": 0.88,
            "pose_confidence": 0.83,
            "coarse_view": "back",
        }],
    }

    result = evaluate_adapted_source_evidence(adaptation, ingest, pose)

    assert result["status"] == "failed"
    assert result["hard_failures"] == ["generated_view_pose_identity_gate_failed"]


def test_text_generated_view_role_mismatch_fails_closed_and_can_be_repaired(tmp_path: Path) -> None:
    generated = (tmp_path / "generated_front.png").resolve()
    _write_image(generated, "yellow")
    adaptation = {
        "status": "prepared",
        "mode": "text_conditioned_generated_views",
        "source_prompt": "a yellow pear with a brown stem",
        "generation_subject_prompt": "a yellow pear with a brown stem",
        "prepared_paths": [str(generated)],
        "generated_view_count": 1,
        "generated_views": [{"path": str(generated), "requested_role": "front", "source_observed": False}],
        "claims": {},
    }
    ingest = {"images": [{"capture_id": "generated-1", "source": str(generated)}]}
    pose = {
        "status": "passed",
        "metrics": {"angular_coverage_degrees": 180.0},
        "views": [{
            "capture_id": "generated-1",
            "identity_consistency": 0.91,
            "subject_completeness": 0.88,
            "pose_confidence": 0.83,
            "coarse_view": "left",
        }],
    }

    evaluated = evaluate_adapted_source_evidence(adaptation, ingest, pose)
    assert evaluated["status"] == "failed"
    assert evaluated["generated_view_evidence"][0]["requested_role_matched"] is False

    prompts: list[str] = []
    repaired = regenerate_mismatched_text_views(
        evaluated,
        output_dir=tmp_path / "repair",
        image_generator=lambda prompt: prompts.append(prompt) or _png_bytes("yellow"),
    )
    assert repaired["prepared_paths"] != adaptation["prepared_paths"]
    assert repaired["generated_views"][0]["provenance"] == "configured_text_conditioned_pose_repair"
    assert "pose-correction edit anchored to the supplied canonical identity image" in prompts[0]

    repaired_path = repaired["generated_views"][0]["path"]
    repaired_ingest = {"images": [{"capture_id": "generated-2", "source": repaired_path}]}
    visually_ambiguous_pose = {
        "status": "passed",
        "metrics": {"angular_coverage_degrees": 180.0},
        "views": [{
            "capture_id": "generated-2",
            "identity_consistency": 0.91,
            "subject_completeness": 0.88,
            "pose_confidence": 0.83,
            "coarse_view": "left",
            "azimuth_degrees": 90.0,
        }],
    }
    contracted = apply_repaired_generation_pose_contract(repaired, repaired_ingest, visually_ambiguous_pose)
    assert contracted["views"][0]["coarse_view"] == "front"
    assert contracted["views"][0]["azimuth_degrees"] == 0.0
    assert contracted["views"][0]["pose_role_visually_observed"] is False
    assert contracted["generation_pose_contracts"][0]["visual_coarse_view_before_contract"] == "left"

    revalidated = evaluate_adapted_source_evidence(repaired, repaired_ingest, contracted)
    assert revalidated["status"] == "failed"
    assert revalidated["generated_view_evidence"][0]["requested_role_matched"] is True


def test_pose_repair_uses_canonical_front_as_immutable_edit_reference(tmp_path: Path) -> None:
    front = (tmp_path / "front.png").resolve()
    mismatched = (tmp_path / "mismatched.png").resolve()
    _write_image(front, "red")
    _write_image(mismatched, "blue")
    adaptation = {
        "status": "failed", "mode": "text_conditioned_generated_views",
        "source_prompt": "one physical subject", "generation_subject_prompt": "one physical subject",
        "prepared_paths": [str(front), str(mismatched)], "generated_view_count": 2,
        "generated_views": [
            {"path": str(front), "requested_role": "front", "source_observed": False},
            {"path": str(mismatched), "requested_role": "left side", "source_observed": False},
        ],
        "generated_view_evidence": [
            {"path": str(front), "requested_role_matched": True},
            {"path": str(mismatched), "requested_role_matched": False},
        ],
    }
    observed: dict[str, bytes | str] = {}

    def editor(prompt: str, image: bytes, mask: bytes) -> bytes:
        observed.update(prompt=prompt, image=image, mask=mask)
        return _png_bytes("green")

    repaired = regenerate_mismatched_text_views(
        adaptation, output_dir=tmp_path / "repair", image_editor=editor,
    )

    assert str(observed["prompt"]).find("immutable identity and style reference") >= 0
    with Image.open(io.BytesIO(bytes(observed["image"]))) as reference:
        assert reference.convert("RGB").getpixel((512, 512)) == (255, 0, 0)
    assert bytes(observed["mask"]).startswith(b"\x89PNG")
    assert repaired["generated_views"][1]["identity_reference_path"] == str(front)


def test_generation_contract_uses_requested_azimuth_for_symmetric_subject(tmp_path: Path) -> None:
    roles = ("front", "left side", "back", "right three-quarter")
    paths = [(tmp_path / f"generated_{index}.png").resolve() for index in range(4)]
    for path in paths:
        _write_image(path, "yellow")
    adaptation = {
        "generated_views": [
            {
                "path": str(path),
                "requested_role": role,
                "provenance": (
                    "configured_text_conditioned_image_generation"
                    if index == 0
                    else "configured_text_conditioned_pose_repair"
                ),
            }
            for index, (path, role) in enumerate(zip(paths, roles))
        ]
    }
    ingest = {
        "images": [
            {"capture_id": f"capture-{index}", "source": str(path)}
            for index, path in enumerate(paths)
        ]
    }
    pose = {
        "status": "failed",
        "agent": {"status": "succeeded"},
        "metrics": {"capture_count": 4, "angular_coverage_degrees": 135.0},
        "hard_failures": ["object_angular_coverage_insufficient"],
        "views": [
            {
                "capture_id": f"capture-{index}",
                "identity_consistency": 0.95,
                "subject_completeness": 0.95,
                "pose_confidence": 0.9,
                "coarse_view": ("front", "front", "right", "front")[index],
                "azimuth_degrees": (-45.0, 90.0, 180.0, -45.0)[index],
                "elevation_degrees": 0.0,
            }
            for index in range(4)
        ],
    }

    contracted = apply_repaired_generation_pose_contract(adaptation, ingest, pose)

    assert contracted["status"] == "passed"
    assert contracted["hard_failures"] == []
    assert contracted["metrics"]["angular_coverage_degrees"] == 180.0
    assert [view["azimuth_degrees"] for view in contracted["views"]] == [0.0, 90.0, 180.0, -45.0]
    assert contracted["claims"]["can_claim_object_centric_pose_graph"] is True
