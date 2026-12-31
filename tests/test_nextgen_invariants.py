"""Small CPU-only checks for the contracts between clustering and local mining."""
import math
import sys
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from extractor.nextgen.bootstrap_bank import BootstrapVector, independent_vectors, load, merge_profile, save
from extractor.nextgen.bootstrap_training import collect_vectors
from extractor.nextgen.candidate_topology import CandidateTopology
from extractor.nextgen.cluster_gate import apply_cluster_gate
from extractor.nextgen.cluster_reporting import summarize
from extractor.nextgen.cluster_runtime import ClusterAnalyzer
from extractor.nextgen.embedding_cache import EmbeddingCache, cache_key
from extractor.nextgen.episode_manifold import Anchor, EpisodeManifold
from extractor.nextgen.feature_pyramid import pyramid_spans
from extractor.nextgen.identity_cluster import AssignResult, Cluster, TargetProfile, TurnEvidence, assign_target
from extractor.nextgen.identity_trajectory import IdentityTrajectory
from extractor.nextgen.quality_fusion import estimate_noise_floor, measure_quality, quality_weights
from extractor.nextgen.scene_dialogue import SceneDialogue
from extractor.nextgen.speaker_discovery import discover_episode_speakers, select_pure_seeds
from extractor.nextgen.temporal_mining import TemporalMiner
from extractor.types import CandidateSentence, TimeSpan


TARGET, OTHER, THIRD = np.eye(3)
PROFILE = TargetProfile(TARGET, TARGET, .55, .55)


def _voice(cosine):
    return cosine * TARGET + math.sqrt(1. - cosine ** 2) * OTHER


def _turn(index, vector=TARGET, duration=3., **views):
    start = 3. * index
    return TurnEvidence(index, start, start + duration, duration, vector, vector, **views)


def _cluster(cid, members, vector=TARGET, **views):
    return Cluster(cid, members, vector, vector, 1., 1., 3. * len(members), **views)


def _analyzer(profile=PROFILE):
    # Keep real scoring, exclusion and rescue logic. No encoder or audio file is opened.
    analyzer = ClusterAnalyzer.__new__(ClusterAnalyzer)
    analyzer.profile = profile
    analyzer.source_hash = "a" * 64
    analyzer.negatives = ()
    analyzer.waveform = analyzer.relative_window_energy = analyzer.prefetch = None
    analyzer.embed = Mock(side_effect=AssertionError("Unexpected embedding request"))
    return analyzer


def _four_view_case(require_dominant):
    # Both clusters qualify, but the longer one's character and actor views fail the union.
    voice, view = _voice(.8), _voice(.42)
    profile = replace(PROFILE, anime_char_centroid=TARGET, anime_va_centroid=TARGET)
    turns = [_turn(0, anime_char=TARGET, anime_va=TARGET),
             _turn(1, voice, anime_char=view, anime_va=view),
             _turn(2, voice, anime_char=view, anime_va=view)]
    clusters = [_cluster(9, (1, 2), voice, anime_char_centroid=view, anime_va_centroid=view),
                _cluster(7, (0,), anime_char_centroid=TARGET, anime_va_centroid=TARGET)]
    result = assign_target(turns, clusters, profile, require_dominant=require_dominant)
    return _analyzer(profile), turns, result


def _stage_backends():
    return patch.dict(sys.modules, {
        "torch": SimpleNamespace(Tensor=np.ndarray), "torchaudio": SimpleNamespace(),
        "soundfile": SimpleNamespace(), "extractor.filters": Mock(),
        "extractor.speaker": Mock(DualSpeakerVerifier=Mock, SpeakerMatchProfile=Mock),
    })


class NextGenInvariants(unittest.TestCase):
    def test_continuous_shout_uses_episode_silence_even_between_loud_neighbors(self):
        wave = np.zeros(2 * 16000, dtype=np.float32)
        wave[6400:19200] = 1.  # Loud speech immediately before and after the shout.
        wave[8000:17600] = np.sin(2 * np.pi * 200 * np.arange(9600) / 16000)
        local = measure_quality(wave, .5, 1.1)
        corrected = measure_quality(wave, .5, 1.1, noise_floor=estimate_noise_floor(wave))
        self.assertLess(local["snr_db"], 1.)
        self.assertGreater(corrected["snr_db"], 30.)
        self.assertEqual(corrected["voiced_fraction"], local["voiced_fraction"])
        self.assertGreater(quality_weights(corrected)["primary"], quality_weights(local)["primary"])
        self.assertEqual(measure_quality(wave, 0., 2., noise_floor=.1), measure_quality(wave, 0., 2.))

    def test_bootstrap_bank_round_trips_mixed_character_vectors_and_legacy_files(self):
        legacy = BootstrapVector("a" * 64, 0., 1., 1., TARGET, TARGET, .9, (("c" * 64, 1., 2.),))
        recent = BootstrapVector("b" * 64, 0., 1., 1., OTHER, THIRD, .8, anime_char=3. * TARGET)
        profile = replace(PROFILE, anime_char_centroid=TARGET)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank.npz"
            save(path, [legacy], source_ids=[legacy.source_sha256], context={"role": "target"})
            with np.load(path, allow_pickle=False) as payload:
                self.assertNotIn("anime_char", payload.files)
                self.assertNotIn("has_anime_char", payload.files)
            meta, (old,) = load(path, profile=profile)
            self.assertEqual(meta["context"], {"role": "target"})
            self.assertIsNone(old.anime_char)
            self.assertEqual(old.supports, legacy.supports)

            save(path, [recent, old], source_ids=[legacy.source_sha256, recent.source_sha256])
            _, (missing, present) = load(path, profile=profile)
            self.assertIsNone(missing.anime_char)
            np.testing.assert_allclose(present.anime_char, TARGET)
            with self.assertLogs("extractor.nextgen.bootstrap_bank", level="WARNING"):
                self.assertEqual(load(path, profile=replace(profile, anime_char_centroid=TARGET[:2])), ({}, []))
            with np.load(path, allow_pickle=False) as payload:
                arrays = dict(payload)
            arrays["anime_char"][0, 0] = np.nan
            np.savez(path, **arrays)
            with self.assertLogs("extractor.nextgen.bootstrap_bank", level="WARNING"):
                self.assertEqual(load(path), ({}, []))

    def test_bank_merge_keeps_user_anchor_and_filters_character_drift_from_all_views(self):
        profile = replace(PROFILE, anime_char_centroid=TARGET, anime_char_reference_floor=.65)
        first = BootstrapVector("a" * 64, 0., 2., 2., OTHER, THIRD, anime_char=_voice(.6))
        second = BootstrapVector("b" * 64, 0., 1., 1., THIRD, OTHER, anime_char=TARGET)
        legacy = BootstrapVector("c" * 64, 0., 1., 1., OTHER, OTHER)
        drift = BootstrapVector("d" * 64, 0., 12., 12., -TARGET, -TARGET, anime_char=_voice(.4))
        merged = merge_profile(profile, [first, second, legacy, drift])
        for center, bank in ((merged.primary_centroid, 3 * OTHER + THIRD),
                             (merged.secondary_centroid, 2 * THIRD + 2 * OTHER),
                             (merged.anime_char_centroid, 2 * _voice(.6) + TARGET)):
            expected = .7 * TARGET + .3 * bank / np.linalg.norm(bank)
            np.testing.assert_allclose(center, expected / np.linalg.norm(expected), atol=1e-7)
        self.assertIs(merge_profile(profile, [drift]), profile)
        self.assertIs(merge_profile(profile, [legacy]).anime_char_centroid, TARGET)
        with self.assertRaises(ValueError):
            merge_profile(profile, [first], bank_weight=.51)

    def test_collected_character_drift_cannot_expand_the_target_profile(self):
        profile = replace(PROFILE, anime_char_centroid=TARGET, anime_char_reference_floor=.65)
        turn = _turn(0, _voice(.9), anime_char=_voice(.4))
        target = _cluster(7, (0,), turn.primary, is_target=True)
        result = AssignResult((target,), 7, (True,), (7,), "target_cluster_found")
        vectors, audit = collect_vectors(_analyzer(profile), [turn], result)
        self.assertTrue(audit["qualified"])
        vector, = vectors
        np.testing.assert_array_equal(vector.anime_char, turn.anime_char)
        self.assertIs(merge_profile(profile, vectors), profile)

    def test_discovery_carves_track2_masks_in_order(self):
        # Import the stage without its model backends. The actual crop and audit run on NumPy PCM.
        with _stage_backends():
            from extractor.stages.multi_speaker import _carve_discovery_track2

        wave = np.zeros(7 * 16000, dtype=np.float32)
        rejected = []
        masks = dict(track2_extra_overlap=[TimeSpan(1., 3.)], track2_extra_singing=[TimeSpan(2., 4.)],
                     min_output_seconds=.35)
        clean = _carve_discovery_track2([TimeSpan(0., 6.)], wave, rejected, use_singing=True, **masks)
        self.assertEqual(clean, [TimeSpan(0., 1.), TimeSpan(4., 6.)])
        self.assertEqual([(r.start, r.end, r.reject_reason) for r in rejected],
                         [(1., 3., "检测到双轨多人重叠区间"), (3., 4., "检测到双轨歌声区间")])
        clean = _carve_discovery_track2([TimeSpan(0., 6.)], wave, [], use_singing=False, **masks)
        self.assertEqual(clean, [TimeSpan(0., 1.), TimeSpan(3., 6.)])

    def test_final_track_veto_discards_prototypes_and_same_episode_descendants(self):
        source = "a" * 64
        clean = BootstrapVector(source, 2., 3., 1., TARGET, TARGET, supports=(("b" * 64, 1., 2.),))
        pending = (
            replace(clean, start=.01, end=1.01),  # Just 10 ms of the late overlap.
            replace(clean, start=3., end=4., supports=((source, 0., .5), (source, 1.9, 2.5))),
            replace(clean, start=4., end=5.),
            replace(clean, start=5., end=6., supports=((source, 6., 7.),)),
            clean,  # Edge contact and a different episode's support are both safe.
        )
        with _stage_backends():
            from extractor import pipeline_common as common
            from extractor.stages import dual_track, s03_guards
            from extractor.stages.s05_identity import IdentityInput

            pipeline = s03_guards.S03GuardsMethods()
            pipeline.options = common.PipelineOptions(user_excluded_spans=((4.5, 5.),))
            pipeline._last_episode_cross_vectors = pending
            pipeline._direct_identity_blocks = ((6.5, 7.),)
            pipeline._stage_audit, pipeline._cluster_report = {}, None
            pipeline._speaker_change_points = pipeline._candidate_cut_anchors = pipeline._raw_blocked_spans = ()
            pipeline._trace_spans = Mock()
            pipeline._merge_short_silence_same_speaker = pipeline._split_micro_window_changes = Mock(return_value=[])
            value = IdentityInput(pipeline, np.zeros(7 * 16000), [], [], None, None, [], [], Path("stem.wav"),
                                  [], [], Path("raw.wav"), source, "job", common._noop_progress)
            guide = SimpleNamespace(aligned=True, overlapping_speech_spans=lambda: [])
            # Track two supplies a physical veto even when no cue survives for a second analyzer.
            with patch.object(dual_track.ContinuousIdentityStage, "run", return_value=dual_track.IdentityOutput([], None)):
                dual_track.run_tracks(value, guide, [], precomputed_cue_spans=[], track2_extra_overlap=[TimeSpan(1., 2.)])
        self.assertEqual(pipeline._last_episode_cross_vectors, (clean,))

    def test_anime_profile_skips_short_references_without_reindexing_other_views(self):
        # Leave the real 16 kHz length gate in front of the simulated encoder.
        class Samples(np.ndarray):
            def numel(self):
                return self.size

        def encode(path):
            if path == short:
                speechbrain_compatible_fbank(np.full(3199, .1, dtype=np.float32))
                self.fail("An undersized reference reached the encoder")
            return (THIRD, TARGET) if path == first else (TARGET, THIRD)

        first, short, last = map(Path, ("first.wav", "short.wav", "last.wav"))
        vectors = {first: TARGET, short: OTHER, last: THIRD}
        analyzer = _analyzer()
        analyzer.references, analyzer.negative_groups = [first, short, last], ()
        analyzer.tertiary = analyzer.quaternary = None
        analyzer.anime_encoders = (object(), object())
        analyzer._file_embedding = lambda path: (vectors[path], vectors[path])
        analyzer._file_embedding_anime = encode
        torch = MagicMock(isfinite=np.isfinite, as_tensor=lambda samples, **kw: samples.view(Samples))
        with patch.dict(sys.modules, {"torch": torch}), self.assertLogs("extractor.nextgen.cluster_runtime"):
            from extractor.nextgen.anime_embedding import speechbrain_compatible_fbank

            mixed, _ = analyzer._profiles()
            self.assertEqual(analyzer.purified_reference_indexes, (0, 2))
            np.testing.assert_array_equal(mixed.primary_references, [TARGET, THIRD])
            np.testing.assert_array_equal(mixed.anime_char_references, [THIRD, TARGET])
            np.testing.assert_array_equal(mixed.anime_va_references, [TARGET, THIRD])

            analyzer.references = [short]
            fallback, _ = analyzer._profiles()
            self.assertEqual(analyzer.purified_reference_indexes, (0,))
            np.testing.assert_array_equal(fallback.primary_centroid, OTHER)
            self.assertIsNone(fallback.anime_char_centroid)
            self.assertIsNone(analyzer.anime_encoders)

    def test_tied_observations_give_identical_noise_and_decoding_in_either_order(self):
        from extractor.nextgen.identity_trajectory import _Observation

        rows = [dict(span=[start, start + 2], scale="whole", accepted=True,
                     identity_evidence={"channel_evidence": {"primary": strength, "secondary": strength}})
                for start, strength in ((0, 1.), (0, 3.), (1, 2.), (1, 4.))]
        # Force hash collisions so set iteration exposes the differing insertion orders.
        with patch.object(_Observation, "__hash__", lambda self: 0):
            forward, reverse = (IdentityTrajectory(order, {}, ()) for order in (rows, rows[::-1]))
        self.assertEqual([item.value for item in forward.observations], list(map(math.asinh, (1., 3., 2., 4.))))
        self.assertEqual(forward.observations, reverse.observations)
        self.assertGreater(forward.noise, 0)
        self.assertEqual(forward.noise, reverse.noise)
        self.assertEqual(forward.decode(0., 3., .35), [(0., 3.)])
        self.assertEqual(reverse.decode(0., 3., .35), [(0., 3.)])

    def test_confirmed_other_blocks_decoding_and_overlapping_prototypes(self):
        whole = dict(span=[0., 3.], scale="whole", accepted=True, primary=.9, secondary=.9,
                     cm_p=.3, cm_s=.3, identity_evidence={
                         "channel_evidence": {"primary": 2., "secondary": 2.},
                         "exclusion_evidence": {"strict_passed": True}})
        other = dict(whole, span=[1., 1.5], scale="micro", accepted=False, micro_state="other",
                     rival_evidence=[dict(cluster_id=9, primary=.9, secondary=.85,
                                          target_primary=.65, target_secondary=.55, supported=True)],
                     rival_resolution={"confirmed_ids": [9]})
        negative = dict(other, span=[1.25, 1.75], identity_evidence={
            "channel_evidence": {"primary": -2., "secondary": -2.}})
        bare = dict(span=[1.5, 2.], scale="micro", accepted=False, micro_state="other")
        rows = [whole, other, negative, bare]
        trajectory = IdentityTrajectory(rows, {}, ())
        micros = [r for r in trajectory.observations if r.kind == "micro"]
        np.testing.assert_allclose([r.value for r in micros], [-math.asinh(v) for v in (.25, 2., 1.)])
        self.assertEqual(trajectory._micro_barriers, set(micros))
        self.assertEqual(trajectory.assess(1., 2.)["blocked_fraction"], 1.)
        self.assertEqual(trajectory.decode(0., 3., .35), [(0., 1.), (2., 3.)])

        turns = [_turn(0)]
        analyzer = _analyzer()
        analyzer.embed = Mock(return_value=(TARGET, TARGET))
        miner = TemporalMiner(analyzer, turns, assign_target(turns, [_cluster(7, (0,))], PROFILE),
                              .06, (), None)
        miner.clean["0"] = [[0., 3.]]
        miner.local["0"] = [*rows, dict(whole, scale="meso", span=[2., 3.])]
        analyzer.anime_cache = EmbeddingCache(Path("."), enabled=False)
        key = cache_key(analyzer.source_hash, 2., 3., analyzer.anime_hash)
        analyzer.anime_cache.put_many([(key, (OTHER, THIRD))])
        with patch.object(analyzer, "embed_anime", side_effect=AssertionError("Unexpected anime inference")):
            miner._collect_prototypes()
        self.assertEqual([(v.start, v.end) for v in miner.prototypes], [(2., 3.)])
        np.testing.assert_array_equal(miner.prototypes[0].anime_char, OTHER)

        excluded = dict(whole, span=[1., 1.5], scale="micro", accepted=False, micro_state="uncertain",
                        identity_evidence={"exclusion_evidence": {"conflict": True}})
        self.assertEqual(IdentityTrajectory([whole, excluded], {}, ()).assess(1., 1.5)["blocked_fraction"], 1.)
        local = {"0": [whole]}
        self.assertEqual(len(collect_vectors(analyzer, turns, miner.candidates, local=local)[0]), 1)
        local["overlapping_turn"] = [excluded]
        self.assertEqual(collect_vectors(analyzer, turns, miner.candidates, local=local)[0], [])

        analyzer._temporal_miner = SimpleNamespace(profile=PROFILE, blocked=(), local={},
            _check=Mock(return_value=[dict(whole, exclusion_margins_passed=True, cohort_passed=True)]))
        analyzer.confirmed_change_points = (0., 3.)
        self.assertTrue(analyzer.certify_exact_interval(0., 3.)["passed"])
        analyzer.confirmed_change_points = (1.5,)
        certificate = analyzer.certify_exact_interval(0., 3.)
        self.assertTrue(certificate["positive_conflict"])
        self.assertFalse(certificate["passed"])

    def test_gate_carves_veto_before_synthesis_and_retires_parent_scores(self):
        turns = [_turn(0)]
        result = AssignResult((_cluster(7, (0,), is_target=True),), 7, (True,), (7,),
                              "target_cluster_found", diagnostics={"accepted_spans": [[0., 3.]]})
        whole = dict(span=[0., 3.], scale="whole", accepted=True,
                     identity_evidence={"channel_evidence": {"primary": 2., "secondary": 2.}})
        veto = CandidateSentence(1., 2., "", diagnostics={"excluded_role_rejected": True})
        accepted = []
        with patch.dict(sys.modules, {"torch": SimpleNamespace(Tensor=np.ndarray)}):
            with patch.object(CandidateTopology, "merge", autospec=True, side_effect=CandidateTopology.merge) as merge:
                apply_cluster_gate(accepted, [veto], turns, result, mode="enforce", min_seconds=.35,
                                   local={"0": [whole]})
            self.assertEqual(set(map(tuple, merge.call_args.args[1])), {(0., 1.), (2., 3.)})
            self.assertEqual(result.diagnostics["trajectory_spans"], [[0., 1.], [2., 3.]])
            self.assertEqual([(c.start, c.end) for c in accepted], [(0., 1.), (2., 3.)])
            self.assertTrue(all(c.diagnostics["cluster_span_synthesized"] for c in accepted))

            parent = CandidateSentence(0., 3., "", accepted=True, speaker_score=.95,
                window_min_score=.9, window_p20_score=.92, speaker_vote_ratio=1., window_vote_ratio=1.,
                diagnostics={"eres_score": .95, "exact_multichannel_certificate": {"span": [0., 3.]}})
            accepted = [parent]
            result = replace(result, diagnostics={"accepted_spans": [[.5, 2.5]]})
            apply_cluster_gate(accepted, [], turns, result, mode="enforce")
        child, = accepted
        self.assertEqual((child.start, child.end), (.5, 2.5))
        self.assertTrue(child.diagnostics["cluster_cropped"])
        self.assertEqual((child.speaker_score, child.window_min_score, child.window_p20_score,
                          child.speaker_vote_ratio, child.window_vote_ratio), (0.,) * 5)
        self.assertFalse({"eres_score", "exact_multichannel_certificate"} & child.diagnostics.keys())

    def test_four_view_rival_survives_temporal_initialization(self):
        analyzer, turns, result = _four_view_case(require_dominant=False)
        self.assertEqual(result.diagnostics["family_cluster_ids"], [7])
        self.assertEqual(result.diagnostics["competitor_cluster_ids"], [9])
        self.assertIn(9, result.diagnostics["qualified_cluster_ids"])
        miner = TemporalMiner(analyzer, turns, result, .06, (), None)
        self.assertEqual([c.cluster_id for c in miner.competitors], [9])
        # The only competitor contains the probe. Scene geometry must see no independent rival.
        row, = miner._check([(turns[1].start, turns[1].end)], analyzer.profile, scene=True)
        self.assertIsNone(row["identity_evidence"]["manifold"]["margin"])
        excluded = miner._excluded_clusters(0., 3. + 1e-10)
        self.assertEqual(excluded, {7})
        self.assertEqual(miner._excluded_clusters(0., 3. + 1 / 16000), {7, 9})
        miner.manifold.register_same_va(7, OTHER, TARGET)
        views = {"anime_char": OTHER, "anime_va": TARGET}
        self.assertTrue(miner.manifold.same_va_evidence(views)["conflict"])
        with patch.object(analyzer, "embed_anime", return_value=(OTHER, TARGET)):
            own, = miner._check([(0., 3.)], analyzer.profile, scene=True)
            bank = [BootstrapVector("b" * 64, 0., 3., 3., TARGET, TARGET, anime_char=_voice(.8))]
            expanded, = miner._check([(0., 3.)], merge_profile(analyzer.profile, bank), strict=True)
            self.assertGreater(expanded["anime_char_score"], own["anime_char_score"])
            self.assertEqual(miner._anime_scores(0., 3.)[0], own["anime_char_score"])
        self.assertFalse(own["identity_evidence"]["same_va"]["active"])
        legacy = replace(result, diagnostics={"qualified_cluster_ids": [7, 9]})
        fallback = TemporalMiner(analyzer, turns, legacy, .06, (), None)
        self.assertEqual([c.cluster_id for c in fallback.competitors], [9])

    def test_blocked_turns_cannot_shift_rivals_or_supply_scene_evidence(self):
        turns = [_turn(0), _turn(1, OTHER), _turn(2, OTHER), _turn(3, THIRD)]
        clusters = (_cluster(7, (0,), is_target=True), _cluster(9, (1, 2, 3), (2 * OTHER + THIRD) / math.sqrt(5)))
        result = AssignResult(clusters, 7, (True, False, False, False), (7, 9, 9, 9), "target_cluster_found")
        analyzer = _analyzer()
        analyzer.temporal_blocked_spans = [(9., 12.)]
        miner = TemporalMiner(analyzer, turns, result, .06, (), None)
        rival, = miner.competitors
        self.assertEqual((rival.members, rival.total_speech_seconds), ((1, 2), 6.))
        np.testing.assert_allclose([rival.primary_centroid, rival.secondary_centroid], [OTHER, OTHER])
        scene = SceneDialogue(miner.unblocked_turns, miner.competitors, PROFILE,
                              [Anchor(0, 0., 3., TARGET, TARGET, 1., {})], miner.manifold.scales)
        probe = (OTHER, OTHER, 3., 6.)
        self.assertIn("9", scene.evaluate(*probe, excluded_cluster_ids=())["active_cast"])
        self.assertIsNone(scene.evaluate(*probe))

    def test_competitor_must_win_both_views_in_the_same_cluster(self):
        # The rival scores above .87 against the probe, but only .49 against the reference.
        probe, rival = _voice(.85), _voice(.49)
        turns = [_turn(0, probe), _turn(1), _turn(2)]
        clusters = [_cluster(7, (0, 1, 2))]
        for cid, primary, secondary in ((9, rival, THIRD), (11, THIRD, rival)):
            members = (len(turns), len(turns) + 1)
            turns.extend(replace(_turn(i, primary), secondary=secondary) for i in members)
            clusters.append(replace(_cluster(cid, members, primary), secondary_centroid=secondary))
        result = assign_target(turns, clusters, PROFILE, require_dominant=False)
        self.assertEqual(set(result.diagnostics["competitor_cluster_ids"]), {9, 11})
        self.assertTrue(result.membership[0])
        self.assertFalse(result.borderline_membership[0])
        turns[3:5] = [_turn(i, rival) for i in (3, 4)]
        clusters[1] = _cluster(9, (3, 4), rival)
        defeated = assign_target(turns, clusters, PROFILE, require_dominant=False)
        self.assertIn((0, "borderline_defeat"),
                      [(row["index"], row["tier"]) for row in defeated.diagnostics["cohort_membership"]])

    def test_non_target_seeds_exclude_mixed_turns_and_legacy_target_windows(self):
        turns = [_turn(0), *(_turn(i, OTHER) for i in range(1, 4))]
        clusters = [_cluster(7, (0,)), _cluster(9, (1, 2, 3), OTHER)]
        result = assign_target(turns, clusters, PROFILE)
        result = replace(result, membership=(True, True, False, False),
                         diagnostics={**result.diagnostics, "turn_clean_spans": {"2": [[6.5, 7.]]}})
        report = summarize(result, turns, [
            {"kind": "entire_other", "span": [6., 7.]},
            {"kind": "mixed", "span": [6., 9.], "negative_span": [6.75, 7.25]}])
        self.assertEqual(report["review_check"]["whole_wrong_inside_target"], 1)
        self.assertEqual(report["review_check"]["mixed_clips_in_target"], 1)
        target, other = report["clusters"]
        self.assertTrue(target["members"][0]["accepted_by_cluster"])
        self.assertEqual(select_pure_seeds(target), ())
        certified = dict(target, turn_clean_spans={"0": [[0., 3.]]})
        self.assertEqual([s["turn_index"] for s in select_pure_seeds(certified)], [0])
        self.assertEqual([(m["accepted_by_cluster"], m["contains_target_speech"]) for m in other["members"]],
                         [(False, True), (False, True), (False, False)])
        self.assertEqual([s["turn_index"] for s in select_pure_seeds(other)], [3])

        for member in other["members"]:
            del member["contains_target_speech"]
        other["members"][0]["accepted_by_cluster"] = True
        report["local_windows"] = {"1": [{"span": [3., 6.], "accepted": False}]}
        speaker, = discover_episode_speakers(report)
        self.assertFalse(speaker.is_mixed)
        self.assertEqual([s["turn_index"] for s in speaker.recommended_seeds], [3])

    def test_raw_retry_stays_out_of_bootstrap_across_rounds(self):
        turns = [_turn(0, _voice(.4), duration=.5)]
        target = replace(_cluster(7, (0,), is_target=True), total_speech_seconds=.5)
        candidates = AssignResult((target,), 7, (True,), (7,), "target_cluster_found")
        analyzer = _analyzer()
        analyzer.raw_cache = object()
        analyzer.embed_raw = Mock(return_value=(TARGET, TARGET))
        result, local = TemporalMiner(analyzer, turns, candidates, .06, (), None).run()
        self.assertTrue(local["0"][0]["raw_identity_audit"]["passed"])
        self.assertEqual(result.membership, (True,))
        self.assertEqual(result.diagnostics["raw_rescued_turns"], [0])
        reused, _ = TemporalMiner(analyzer, turns, candidates, .06, (), (result, local)).run()
        self.assertEqual(reused.diagnostics["raw_rescued_turns"], [0])
        vectors, audit = collect_vectors(analyzer, turns, reused)
        self.assertTrue(audit["qualified"])
        self.assertEqual(vectors, [])
        analyzer.embed_raw.assert_called_once_with(0., .5)

    def test_geometry_excludes_self_from_centroids_and_subspaces(self):
        probe = _voice(.8)
        rivals = np.stack([probe, THIRD])
        manifold = EpisodeManifold(PROFILE, rivals, rivals, .06)
        manifold.fit_competitors([], [_cluster(9, (), probe), _cluster(11, (), THIRD)])
        args = (probe, probe, 2., 3.)
        self.assertLess(manifold.geometry(*args)["margin"], 0.)
        self.assertGreater(manifold.geometry(*args, excluded_cluster_ids={9})["margin"], 0.)
        self.assertIsNone(manifold.geometry(*args, excluded_cluster_ids={9, 11})["margin"])
        manifold.fit([Anchor(0, 0., 1., TARGET, TARGET, 1., {})])
        geometry = manifold.geometry(*args, excluded_cluster_ids={9})
        self.assertGreater(geometry["margin"], 0.)
        for channel in ("primary", "secondary"):
            self.assertAlmostEqual(geometry["subspace_projection"][channel]["rival_residual"], 1.)
        empty = manifold.geometry(*args, excluded_cluster_ids={9, 11})
        self.assertIsNone(empty["margin"])
        self.assertEqual(empty["subspace_projection"], {})

    def test_dominance_conflict_is_final_even_after_upstream_promotion(self):
        analyzer, turns, result = _four_view_case(require_dominant=True)
        self.assertEqual(result.reason, "dominance_conflict")
        self.assertIsNone(result.target_cluster_id)
        self.assertEqual(result.target_cluster_ids, ())
        self.assertEqual(result.diagnostics["target_cluster_ids"], [])
        self.assertEqual(result.diagnostics["conflicted_target_cluster_ids"], [7])
        self.assertNotIn("union_clusters", result.diagnostics)
        self.assertFalse(any(result.membership + result.borderline_membership))
        promoted = replace(result, membership=(True, False, False), borderline_membership=(False, True, False))
        final, local = TemporalMiner(analyzer, turns, promoted, .06, (), None).run()
        self.assertFalse(any(final.membership + final.borderline_membership))
        self.assertTrue(final.diagnostics["dominance_conflict"])
        self.assertFalse(final.diagnostics["reference_mining"])
        self.assertEqual(final.diagnostics["accepted_spans"], [])
        self.assertEqual(final.diagnostics["turn_clean_spans"], {})
        self.assertEqual(local, {})

    def test_sample_aligned_vector_and_tertiary_lookup(self):
        turns = [_turn(0, tertiary=TARGET)]
        analyzer = _analyzer(replace(PROFILE, tertiary_centroid=TARGET))
        analyzer.tertiary = object()
        analyzer.embed = Mock(return_value=(OTHER, THIRD))
        analyzer.embed3 = Mock(return_value=OTHER)
        miner = TemporalMiner(analyzer, turns, assign_target(turns, [_cluster(7, (0,))], analyzer.profile),
                              .06, (), None)
        jitter, sample = 1e-10, 1. / 16000
        equivalent, adjacent = (jitter, 3. + jitter), (sample, 3.)
        self.assertIs(miner._vectors(*equivalent)[0], turns[0].primary)
        shifted = miner._vectors(*adjacent)
        self.assertIs(shifted[0], OTHER)
        self.assertIs(shifted[1], THIRD)
        self.assertIs(miner._vectors(sample + jitter, 3. + jitter), shifted)
        rows = miner._check([equivalent, adjacent], analyzer.profile)
        self.assertEqual([r["tertiary_score"] for r in rows], [1., 0.])
        analyzer.embed.assert_called_once_with(*adjacent)
        analyzer.embed3.assert_called_once_with(*adjacent)

        vector = BootstrapVector(analyzer.source_hash, 3., 6., 3., TARGET, TARGET)
        self.assertEqual(independent_vectors([vector], analyzer.source_hash, 0., 3. + 1e-10), [vector])
        self.assertEqual(independent_vectors([vector], analyzer.source_hash, 0., 3. + 1 / 16000), [])
        for level, spans in pyramid_spans(1.021, 3.979):
            self.assertTrue(spans, level)
            self.assertTrue(all(1.021 <= a < b <= 3.979 for a, b in spans), (level, spans))

    def test_broken_feature_storage_falls_back_to_memory_and_incompatible_bank_is_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = EmbeddingCache(Path(directory))
            cache.persist = True
            with closing(cache._store()._connect()) as db, db:
                db.execute("DROP TABLE features")
            compute = Mock(return_value=(TARGET, OTHER))
            with self.assertLogs("extractor.nextgen.embedding_cache", level="WARNING"):
                cache.get_or_compute("pair", compute)
            self.assertFalse(cache.persist)
            np.testing.assert_allclose(cache.get_or_compute("pair", compute), [TARGET, OTHER])
            compute.assert_called_once_with()

        analyzer = _analyzer()
        vector = BootstrapVector("b" * 64, 0., 3., 3., TARGET, TARGET)
        analyzer.cross_bank = (vector, replace(vector, secondary=TARGET[:2]))
        turns = [_turn(0)]
        result = assign_target(turns, [_cluster(7, (0,))], PROFILE)
        with self.assertLogs("extractor.nextgen.bootstrap_bank", level="WARNING"):
            miner = TemporalMiner(analyzer, turns, result, .06, (), None)
        self.assertEqual((analyzer.cross_bank, miner.cross_bank), ((), ()))


if __name__ == "__main__":
    unittest.main()
