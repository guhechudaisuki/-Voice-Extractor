"""Small CPU-only checks for the contracts between clustering and local mining."""
import math
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from extractor.nextgen.bootstrap_training import collect_vectors
from extractor.nextgen.cluster_reporting import summarize
from extractor.nextgen.cluster_runtime import ClusterAnalyzer
from extractor.nextgen.episode_manifold import Anchor, EpisodeManifold
from extractor.nextgen.identity_cluster import AssignResult, Cluster, TargetProfile, TurnEvidence, assign_target
from extractor.nextgen.identity_trajectory import IdentityTrajectory
from extractor.nextgen.speaker_discovery import discover_episode_speakers, select_pure_seeds
from extractor.nextgen.temporal_mining import TemporalMiner
from extractor.types import TimeSpan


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


class NextGenInvariants(unittest.TestCase):
    def test_discovery_carves_track2_masks_in_order(self):
        # Import the stage without its model backends. The actual crop and audit run on NumPy PCM.
        with patch.dict(sys.modules, {
            "torch": SimpleNamespace(Tensor=np.ndarray), "torchaudio": SimpleNamespace(),
            "soundfile": SimpleNamespace(), "extractor.filters": Mock(), "extractor.speaker": Mock(),
        }):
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
        miner._collect_prototypes()
        self.assertEqual([(v.start, v.end) for v in miner.prototypes], [(2., 3.)])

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
        legacy = replace(result, diagnostics={"qualified_cluster_ids": [7, 9]})
        fallback = TemporalMiner(analyzer, turns, legacy, .06, (), None)
        self.assertEqual([c.cluster_id for c in fallback.competitors], [9])

    def test_non_target_seeds_exclude_mixed_turns_and_legacy_target_windows(self):
        turns = [_turn(0), *(_turn(i, OTHER) for i in range(1, 4))]
        clusters = [_cluster(7, (0,)), _cluster(9, (1, 2, 3), OTHER)]
        result = assign_target(turns, clusters, PROFILE)
        result = replace(result, membership=(True, True, False, False),
                         diagnostics={**result.diagnostics, "turn_clean_spans": {"2": [[6.5, 7.]]}})
        report = summarize(result, turns, [])
        target, other = report["clusters"]
        self.assertTrue(target["members"][0]["accepted_by_cluster"])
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


if __name__ == "__main__":
    unittest.main()
