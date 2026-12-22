import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.detection.ml.train.candidate_dataset import (
    FeatureMLCandidateConfig,
    label_candidates,
)
from src.detection.ml.train.expert_labels import (
    ExpertEvent,
    ExpertLabelDataset,
    ExpertLabeledShot,
    ReviewedInterval,
    load_expert_labels,
)
from src.detection.ml.annotation.backend import (
    ANNOTATION_STATUS_FILTERS,
    AnnotationShot,
    build_shot_catalog,
    decimate_minmax,
    default_display_channels,
    filter_shot_catalog_by_status,
)
from src.detection.ml.annotation.store import (
    AnnotationConflictError,
    load_annotation_document,
    upsert_shot_annotation,
)
from src.detection.ml.train.pseudo_labels import PseudoLabelEvent, PseudoLabeledShot
from src.detection.utils.common import CrashCandidate


def pseudo_event(time_s: float) -> PseudoLabelEvent:
    return PseudoLabelEvent(
        time_s=time_s,
        score=1.0,
    )


class ExpertLabelLoadingTest(unittest.TestCase):
    def write_payload(self, payload):
        temporary = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        )
        json.dump(payload, temporary, ensure_ascii=False)
        temporary.close()
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        return temporary.name

    def test_valid_file_is_normalized_and_indexed(self):
        path = self.write_payload({
            "schema_version": 1,
            "shots": [{
                "shot_id": "SHT38818",
                "relative_path": "test1/sht38818.SHT",
                "review_status": "partial",
                "shot_label": "sawtooth",
                "reviewed_intervals_s": [[0.15, 0.21]],
                "events": [{
                    "time_s": 0.18,
                    "label": "sawtooth",
                }],
            }],
        })

        dataset = load_expert_labels(path)

        shot = dataset.by_shot_id()["sht38818"]
        self.assertTrue(shot.is_reviewed(0.18))
        self.assertEqual(shot.positive_events[0].time_s, 0.18)

    def test_event_outside_reviewed_interval_is_rejected(self):
        path = self.write_payload({
            "schema_version": 1,
            "shots": [{
                "shot_id": "sht1",
                "review_status": "partial",
                "shot_label": "sawtooth",
                "reviewed_intervals_s": [[0.1, 0.2]],
                "events": [{"time_s": 0.3, "label": "sawtooth"}],
            }],
        })

        with self.assertRaisesRegex(ValueError, "outside reviewed intervals"):
            load_expert_labels(path)

    def test_unknown_fields_are_rejected(self):
        path = self.write_payload({
            "schema_version": 1,
            "shots": [],
            "typo": True,
        })

        with self.assertRaisesRegex(ValueError, "unknown fields"):
            load_expert_labels(path)

    def test_false_positive_needs_no_redundant_source(self):
        path = self.write_payload({
            "schema_version": 1,
            "shots": [{
                "shot_id": "1",
                "review_status": "partial",
                "shot_label": "uncertain",
                "reviewed_intervals_s": [[0.1, 0.2]],
                "events": [{"time_s": 0.15, "label": "false_positive"}],
            }],
        })

        dataset = load_expert_labels(path)
        self.assertEqual(dataset.shots[0].events[0].label, "false_positive")

    def test_no_sawtooth_is_a_complete_shot_decision(self):
        path = self.write_payload({
            "schema_version": 1,
            "shots": [{
                "shot_id": "1",
                "review_status": "partial",
                "shot_label": "no_sawtooth",
                "reviewed_intervals_s": [[0.0, 0.4]],
                "events": [],
            }],
        })

        with self.assertRaisesRegex(ValueError, "requires review_status='complete'"):
            load_expert_labels(path)


class ExpertCandidateLabelingTest(unittest.TestCase):
    def test_explicit_expert_edits_are_applied_and_missing_event_is_injected(self):
        teacher = PseudoLabeledShot(
            shot_id="shot",
            category="hard",
            relative_path="hard/shot.SHT",
            status="labeled",
            channel="SXR 15 мкм",
            events=(pseudo_event(0.003), pseudo_event(0.007)),
        )
        expert = ExpertLabeledShot(
            shot_id="shot",
            review_status="partial",
            shot_label="sawtooth",
            reviewed_intervals=(ReviewedInterval(0.002, 0.006),),
            events=(
                ExpertEvent(0.003, "false_positive"),
                ExpertEvent(0.004, "sawtooth"),
            ),
        )
        prepared = SimpleNamespace(
            dt=1e-4,
            estimated_period=3e-3,
            time_plasma=np.arange(100, dtype=float) * 1e-4,
        )
        proposals = [
            CrashCandidate(index=30, score=1.0, method="raw"),
            CrashCandidate(index=70, score=1.0, method="raw"),
        ]

        with patch(
            "src.detection.ml.train.candidate_dataset.collect_multisxr_candidates",
            return_value=proposals,
        ):
            shot = label_candidates(
                teacher,
                prepared,
                FeatureMLCandidateConfig(downsample=1),
                expert=expert,
            )

        self.assertEqual(shot.teacher_event_count, 2)
        self.assertEqual(shot.matched_teacher_event_count, 1)
        self.assertEqual(shot.proposal_recall, 0.5)
        self.assertEqual(shot.expert_event_count, 1)
        self.assertEqual(shot.matched_expert_event_count, 0)
        self.assertEqual(shot.expert_proposal_recall, 0.0)
        self.assertEqual(shot.injected_expert_candidate_count, 1)
        by_time = {round(candidate.time_s, 4): candidate for candidate in shot.candidates}
        self.assertEqual((by_time[0.003].label, by_time[0.003].label_source), (0, "expert"))
        self.assertEqual((by_time[0.004].label, by_time[0.004].label_source), (1, "expert"))
        self.assertEqual(by_time[0.004].metadata["proposal_count"], 1)
        self.assertEqual((by_time[0.007].label, by_time[0.007].label_source), (1, "wavelet"))

    def test_empty_expert_event_list_preserves_reviewed_wavelet_events(self):
        teacher = PseudoLabeledShot(
            shot_id="shot",
            category="easy",
            relative_path="easy/shot.SHT",
            status="labeled",
            channel="SXR 15 мкм",
            events=(pseudo_event(0.003), pseudo_event(0.007)),
        )
        expert = ExpertLabeledShot(
            shot_id="shot",
            review_status="complete",
            shot_label="sawtooth",
            reviewed_intervals=(ReviewedInterval(0.0, 0.010),),
            events=(),
        )
        prepared = SimpleNamespace(
            dt=1e-4,
            estimated_period=3e-3,
            time_plasma=np.arange(100, dtype=float) * 1e-4,
        )
        proposals = [
            CrashCandidate(index=30, score=1.0, method="raw"),
            CrashCandidate(index=50, score=1.0, method="raw"),
            CrashCandidate(index=70, score=1.0, method="raw"),
        ]

        with patch(
            "src.detection.ml.train.candidate_dataset.collect_multisxr_candidates",
            return_value=proposals,
        ):
            shot = label_candidates(
                teacher,
                prepared,
                FeatureMLCandidateConfig(downsample=1),
                expert=expert,
            )

        by_time = {round(candidate.time_s, 4): candidate for candidate in shot.candidates}
        self.assertEqual(shot.teacher_event_count, 2)
        self.assertEqual(shot.matched_teacher_event_count, 2)
        self.assertEqual((by_time[0.003].label, by_time[0.003].label_source), (1, "wavelet"))
        self.assertEqual((by_time[0.005].label, by_time[0.005].label_source), (0, "expert"))
        self.assertEqual((by_time[0.007].label, by_time[0.007].label_source), (1, "wavelet"))

    def test_complete_no_sawtooth_rejects_reviewed_wavelet_events(self):
        teacher = PseudoLabeledShot(
            shot_id="shot",
            category="easy",
            relative_path="easy/shot.SHT",
            status="labeled",
            channel="SXR 15 мкм",
            events=(pseudo_event(0.003),),
        )
        expert = ExpertLabeledShot(
            shot_id="shot",
            review_status="complete",
            shot_label="no_sawtooth",
            reviewed_intervals=(ReviewedInterval(0.0, 0.010),),
            events=(),
        )
        prepared = SimpleNamespace(
            dt=1e-4,
            estimated_period=3e-3,
            time_plasma=np.arange(100, dtype=float) * 1e-4,
        )

        with patch(
            "src.detection.ml.train.candidate_dataset.collect_multisxr_candidates",
            return_value=[CrashCandidate(index=30, score=1.0, method="raw")],
        ):
            shot = label_candidates(
                teacher,
                prepared,
                FeatureMLCandidateConfig(downsample=1),
                expert=expert,
            )

        self.assertEqual(shot.teacher_event_count, 0)
        self.assertEqual(shot.candidates[0].label, 0)
        self.assertEqual(shot.candidates[0].label_source, "expert")

    def test_unmatched_proposal_near_uncertain_expert_event_is_ignored(self):
        teacher = PseudoLabeledShot(
            shot_id="shot",
            category="hard",
            relative_path="hard/shot.SHT",
            status="labeled",
            channel="SXR 15 мкм",
            events=(pseudo_event(0.007),),
        )
        expert = ExpertLabeledShot(
            shot_id="shot",
            review_status="partial",
            shot_label="uncertain",
            reviewed_intervals=(ReviewedInterval(0.002, 0.006),),
            events=(ExpertEvent(0.004, "uncertain"),),
        )
        prepared = SimpleNamespace(
            dt=1e-4,
            estimated_period=3e-3,
            time_plasma=np.arange(100, dtype=float) * 1e-4,
        )
        with patch(
            "src.detection.ml.train.candidate_dataset.collect_multisxr_candidates",
            return_value=[CrashCandidate(index=41, score=1.0)],
        ):
            shot = label_candidates(
                teacher,
                prepared,
                FeatureMLCandidateConfig(downsample=1),
                expert=expert,
            )

        self.assertEqual(shot.ignored_candidate_count, 1)
        self.assertEqual(shot.candidates, ())


class AnnotationChannelDefaultsTest(unittest.TestCase):
    def test_only_requested_physics_channels_are_selected_by_default(self):
        available = [
            "SXR 15 мкм",
            "ФДУК  1 (на столб)",
            "D-alpha (на столб)",
            "Ip внутр.(Пр2ВК) (инт.18)",
            "SXR 50 mkm",
            "МГД быстрый зонд рад.",
        ]

        self.assertEqual(
            default_display_channels(available),
            [
                "SXR 50 mkm",
                "Ip внутр.(Пр2ВК) (инт.18)",
                "D-alpha (на столб)",
                "ФДУК  1 (на столб)",
            ],
        )

    def test_missing_default_channel_is_skipped(self):
        self.assertEqual(
            default_display_channels(["SXR 50 mkm", "SXR 80 mkm"]),
            ["SXR 50 mkm"],
        )


class AnnotationCatalogFilterTest(unittest.TestCase):
    def test_catalog_marks_shots_containing_uncertain_events(self):
        pseudo = SimpleNamespace(
            train=(
                PseudoLabeledShot(
                    shot_id="uncertain-shot",
                    category="hard",
                    relative_path="hard/uncertain.SHT",
                    status="labeled",
                    channel="SXR 50 mkm",
                    events=(),
                ),
                PseudoLabeledShot(
                    shot_id="certain-shot",
                    category="hard",
                    relative_path="hard/certain.SHT",
                    status="labeled",
                    channel="SXR 50 mkm",
                    events=(),
                ),
            ),
            validation=(),
        )
        expert = ExpertLabelDataset(
            shots=(
                ExpertLabeledShot(
                    shot_id="uncertain-shot",
                    review_status="partial",
                    shot_label="uncertain",
                    reviewed_intervals=(ReviewedInterval(0.1, 0.2),),
                    events=(ExpertEvent(0.15, "uncertain"),),
                ),
                ExpertLabeledShot(
                    shot_id="certain-shot",
                    review_status="complete",
                    shot_label="sawtooth",
                    reviewed_intervals=(ReviewedInterval(0.1, 0.2),),
                    events=(ExpertEvent(0.15, "sawtooth"),),
                ),
            )
        )

        catalog = build_shot_catalog(pseudo, expert)
        by_id = {item.shot_id: item for item in catalog}

        self.assertTrue(by_id["uncertain-shot"].has_uncertain_events)
        self.assertFalse(by_id["certain-shot"].has_uncertain_events)
        filtered = filter_shot_catalog_by_status(
            catalog, "Содержащие возможную разметку"
        )
        self.assertEqual([item.shot_id for item in filtered], ["uncertain-shot"])

    def test_status_filters_preserve_existing_semantics(self):
        catalog = [
            AnnotationShot("new", "hard", "new.SHT", "train", 0, False),
            AnnotationShot("done", "hard", "done.SHT", "train", 0, True),
            AnnotationShot(
                "uncertain", "hard", "uncertain.SHT", "train", 0, True, True
            ),
        ]

        self.assertIn("Содержащие возможную разметку", ANNOTATION_STATUS_FILTERS)
        self.assertEqual(
            [
                item.shot_id
                for item in filter_shot_catalog_by_status(
                    catalog, "Только неразмеченные"
                )
            ],
            ["new"],
        )
        self.assertEqual(
            [
                item.shot_id
                for item in filter_shot_catalog_by_status(
                    catalog, "Только размеченные"
                )
            ],
            ["done", "uncertain"],
        )


class AnnotationStoreTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "expert.json"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def shot(shot_id="1"):
        return {
            "shot_id": shot_id,
            "relative_path": f"hard/sht{shot_id}.SHT",
            "review_status": "complete",
            "shot_label": "no_sawtooth",
            "reviewed_intervals_s": [[0.0, 0.4]],
            "events": [],
            "note": "",
        }

    def test_atomic_upsert_and_conflict_detection(self):
        initial = load_annotation_document(self.path)
        saved = upsert_shot_annotation(
            self.path, self.shot(), expected_revision=initial.revision
        )
        self.assertTrue(self.path.exists())
        self.assertEqual(saved.payload["shots"][0]["shot_id"], "1")

        with self.assertRaises(AnnotationConflictError):
            upsert_shot_annotation(
                self.path, self.shot("2"), expected_revision=initial.revision
            )

    def test_decimation_keeps_extreme_spike(self):
        time = np.arange(1000, dtype=float)
        values = np.zeros(1000)
        values[437] = 100.0
        reduced_time, reduced_values = decimate_minmax(time, values, max_points=100)
        self.assertLessEqual(len(reduced_time), 102)
        self.assertIn(437.0, reduced_time)
        self.assertIn(100.0, reduced_values)


if __name__ == "__main__":
    unittest.main()
