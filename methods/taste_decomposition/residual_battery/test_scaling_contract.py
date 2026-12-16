"""Scientific acceptance checks: fail closed on plausible but invalid artifacts."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import scaling_contract as C
from scaling_rescore import CheckedScorer,yes_no_mass
from types import SimpleNamespace
import scaling_supervisor as S
import scaling_structure as SS
from scaling_alignment import column_indices
from scaling_aggregate import statistics_for
from scaling_context_readout import summarize as context_summary
from scaling_subsample_alignment import subsample_positions
from unittest.mock import patch


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.out=Path(self.temp.name)
        self.ids=np.array([str(i) for i in range(200)])
        self.reference=np.random.default_rng(11).normal(size=(200,3))
        self.b=dict(blocks=[dict(tag="base",crits=[dict(id=str(j)) for j in range(3)])])
        self.frame=dict(ids=self.ids,A=self.reference)

    def tearDown(self):
        self.temp.cleanup()

    def write_record(self,x,ids=None,bad_anchor=False):
        anchor=np.r_[np.ones((100,3)),np.zeros((50,3))]
        if bad_anchor:
            anchor=1-anchor
        np.savez(self.out/"record__base.npz",X=x,ids=self.ids if ids is None else ids,
                 crit_ids=np.array(["0","1","2"]),Xanchor=anchor,
                 anchor_tags=np.array(["anchor_pos"]*50+["anchor_neg"]*50+["anchor_scram"]*50))

    def test_exact_bank_passes(self):
        self.write_record(self.reference)
        self.assertTrue(C.reproduction_gate("synthetic",self.out,self.b,self.frame)["passed"])

    def test_plausible_correlations_below_preregistered_gate_fail(self):
        x=self.reference+np.random.default_rng(3).normal(scale=.4,size=self.reference.shape)
        self.write_record(x)
        with self.assertRaisesRegex(ValueError,"gate FAILED"):
            C.reproduction_gate("synthetic",self.out,self.b,self.frame)
        rho=json.loads((self.out/"c0_gate.json").read_text())["median_rho"]
        self.assertGreater(rho,.8);self.assertLess(rho,.95)

    def test_row_swap_is_rejected_even_with_unchanged_values(self):
        self.write_record(self.reference,self.ids[::-1])
        with self.assertRaisesRegex(AssertionError,"row order mismatch"):
            C.reproduction_gate("synthetic",self.out,self.b,self.frame)

    def test_failed_anchor_blocks_otherwise_exact_reproduction(self):
        self.write_record(self.reference,bad_anchor=True)
        with self.assertRaisesRegex(ValueError,"gate FAILED"):
            C.reproduction_gate("synthetic",self.out,self.b,self.frame)

    def test_all_constant_bank_cannot_pass_by_nan_comparison(self):
        self.frame["A"]=np.ones_like(self.reference)
        self.write_record(self.frame["A"])
        with self.assertRaisesRegex(ValueError,"gate FAILED"):
            C.reproduction_gate("synthetic",self.out,self.b,self.frame)

    def test_prompt_cache_rejects_changed_prompt_same_shape(self):
        (self.out/"parts").mkdir()
        class Args: chunk=3
        scorer=object.__new__(CheckedScorer);scorer.out=self.out;scorer.args=Args()
        prompts=["original prompt"]
        C.atomic_json(self.out/"parts/x.sha256.json",dict(sha256=C.fingerprint(["sampler","3",*prompts])))
        with self.assertRaisesRegex(ValueError,"Prompt or sampler changed"):
            scorer._run("x",["changed prompt"],"sampler",lambda o:[0],1)

    def test_handoff_cw_and_waiting_a3_reserve_one_lane(self):
        with patch.object(S,"process_args",return_value="bash chain2_sk3.sh"):
            count,_=S.handoff_reservations()
        self.assertEqual(count,2)

    def test_cache_environment_redirects_flashinfer_without_changing_home(self):
        with patch.dict(S.os.environ,{"HOME":"/unavailable/afs"}):
            env=S.runtime_env(7)
        self.assertEqual(env["HOME"],"/unavailable/afs")
        self.assertTrue(env["FLASHINFER_WORKSPACE_BASE"].startswith("/lfs/"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"7")
        for key in ("TORCHINDUCTOR_CACHE_DIR","TORCH_EXTENSIONS_DIR","CUDA_CACHE_PATH"):
            self.assertTrue(env[key].startswith("/lfs/"))

    def test_shared_startup_failure_stops_queue_but_scientific_gate_does_not(self):
        self.assertEqual(S.infrastructure_failure("PermissionError: inaccessible cache\nRuntimeError: Engine core initialization failed"),"filesystem_permissions")
        self.assertEqual(S.infrastructure_failure("RuntimeError: Engine core initialization failed"),"engine_initialization")
        self.assertIsNone(S.infrastructure_failure("CUDA out of memory\nEngine core initialization failed"))
        self.assertIsNone(S.infrastructure_failure("ValueError: C0 gate FAILED: median rho=.80"))

    def test_paragraph_coalescing_keeps_all_sections_in_order(self):
        text="\n\n".join(f"section {i}" for i in range(21))
        parts=SS.chunks(text)
        self.assertEqual(len(parts),8)
        self.assertEqual("\n\n".join(parts),text)

    def test_paragraph_chunks_preserve_question_context(self):
        got=SS.item_chunks(lambda r:'PROMPT: a task\n\nSTORY: "'+r['story']+'"',{'story':'first\n\nsecond'},'story')
        self.assertEqual(got,['PROMPT: a task\n\nSTORY: "first"','PROMPT: a task\n\nSTORY: "second"'])

    def test_paragraph_chunks_preserve_frozen_head_and_tail_once(self):
        def context(row):
            s=row['story'].strip()
            if len(s)>80:s=s[:60]+'\n\n[truncated]\n\n'+s[-20:]
            return 'PROMPT: task\n\nSTORY: '+s
        row={'story':'  \n\n'+'first paragraph. '*20+'\n\nfinal paragraph ends'}
        got=SS.item_chunks(context,row,'story')
        self.assertEqual(sum('final paragraph ends' in s for s in got),1)
        self.assertEqual('\n\n'.join(s.removeprefix('PROMPT: task\n\nSTORY: ') for s in got),context(row).removeprefix('PROMPT: task\n\nSTORY: '))

    def test_fixed_pools_keep_missing_endpoints_missing(self):
        x=np.array([[np.nan,1],[2,3],[4,np.nan]])
        got=SS.pool(x).reshape(2,6)
        np.testing.assert_allclose(got[0],[3,4,2,2,np.nan,4],equal_nan=True)
        np.testing.assert_allclose(got[1],[2,3,1,2,1,np.nan],equal_nan=True)

    def test_evidence_invalid_offsets_cannot_create_position_features(self):
        got=SS.evidence('{"score": 0.5, "start": -1, "end": 50}',"abc","4tok")
        self.assertEqual(got[0],.5);self.assertTrue(np.isnan(got[1:]).all())
        np.testing.assert_allclose(SS.evidence('{"score": 7, "start": 1, "end": 3}',"abcd","0-10"),[7,.25,.5])

    def test_criterion_permutation_uses_ids_and_rejects_missing_columns(self):
        self.assertEqual(column_indices(["A02","A01"],["A01","A02"]),[1,0])
        with self.assertRaises(ValueError):column_indices(["A01","A01"],["A01","A02"])
        with self.assertRaises(ValueError):column_indices(["A01","A03"],["A01","A02"])

    def test_cross_task_medians_exclude_small_gaps_and_separate_F_protocols(self):
        rows=[dict(cell="new",F_protocol="frozen_T0_masked",ledger_gap_record=.03,ledger_share_C1=.3,ledger_share_F=.8),
              dict(cell="pilot",F_protocol="pilot_raw_top20",ledger_gap_record=.04,ledger_share_C1=.5,ledger_share_F=.2),
              dict(cell="tiny",F_protocol="frozen_T0_masked",ledger_gap_record=.001,ledger_share_C1=100,ledger_share_F=200)]
        result=statistics_for(rows)["ledger"]
        self.assertEqual(result["eligible_cells"],["new","pilot"])
        self.assertAlmostEqual(result["median_share_C1"],.4)
        self.assertNotIn("median_share_F",result)
        self.assertEqual(result["F_by_protocol"]["frozen_T0_masked"]["median_share_F"],.8)
        self.assertEqual(result["F_by_protocol"]["pilot_raw_top20"]["median_share_F"],.2)

    def test_holistic_mass_uses_frozen_ids_and_fails_without_mass(self):
        output=SimpleNamespace(outputs=[SimpleNamespace(logprobs=[{7:SimpleNamespace(logprob=np.log(.7),decoded_token="▁Yes"),
                                                                  8:SimpleNamespace(logprob=np.log(.3),decoded_token="▁No")}])])
        np.testing.assert_allclose(yes_no_mass(output,{7},{8}),[.7,1.])
        with self.assertRaisesRegex(ValueError,"No finite Yes/No mass"):
            yes_no_mass(output,{9},{10})

    def test_within_context_gap_does_not_inherit_pooled_ranking_difference(self):
        y=np.array([0,1,0,1]);g=np.array(['a','a','b','b'])
        va=np.array([.1,.2,.8,.9]);vat=np.array([0.,1.,0.,1.])
        out=context_summary(y,g,dict(record_VA=va,record_VAT=vat,sampled_VA=va,sampled_VAT=vat,
                                    fused_VA=va,combined_VA=va,combined_VAT=vat),n_boot=100)
        self.assertEqual(out["macro"]["gap_record"]["estimate"],0.)
        self.assertEqual(out["n_mixed_contexts"],2)

    def test_subsample_alignment_keeps_duplicate_ids_as_distinct_rows(self):
        ids=['same','same','third','fourth'];y=np.array([0,1,0,1])
        np.testing.assert_array_equal(subsample_positions(ids,y,ids,42,500),np.arange(4))
        with self.assertRaises(ValueError):subsample_positions(ids,y,['same','third'],42,500)


if __name__=="__main__":
    unittest.main()
