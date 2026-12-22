import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

s=importlib.util.spec_from_file_location("hf",Path(__file__).resolve().parents[1]/"benchmarks/hostpack_abba_fixture.py")
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix="fastly-arm-tests.")
        cls.root=Path(cls.tmp.name)/"block";cls.summary=m.run_fixture(cls.root)
        cls.raw=m.read_json((cls.root/"00-stock"/"arm.json").read_bytes())
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_four_real_fresh_children_equal_input_runtime_selected_path(self):
        z=self.summary;self.assertEqual(z["sequence"],["stock","packed","packed","stock"])
        self.assertIs(z["native_or_performance"],False);self.assertEqual(z["status"],"PASS_FIXTURE_ONLY")
        block=z["samples"];m.check_block(block)
        self.assertEqual(len({r["pid"] for r in block}),4)
        self.assertTrue(all(r["pid"]!=os.getpid() for r in block))
        for i,sample in enumerate(block):
            raw=(self.root/f"{i:02d}-{sample['arm']}"/"arm.json").read_bytes()
            self.assertEqual(sample["raw_sha256"],m.digest(raw))
            envelope=m.read_json(raw)
            self.assertEqual(envelope["schema"],m.MARK)  # bare output is never a native record
            with self.assertRaises(ValueError): m.fields(envelope,sample["arm"],sample["pid"])
            er=envelope["engine_record"];m.fields(er,sample["arm"],sample["pid"])
            obs=er["synthetic_fixture"]
            for key in ("input_sha256","prompt_sha256","weights_sha256","tokens_sha256","staged_sha256","runtime","env_sha256"):
                self.assertEqual(obs[key],z[key])
        self.assertEqual(z["tokens_sha256"],"be28d25ff3a983561a410250c15813bfa32b391e793b3f202fcbeab43c440dfd")
        self.assertEqual(z["staged_sha256"],"1ab350e3472facdd46e6c42bea8c4bcb788d5d5b3546fdd116a97db8f1f1f759")

    def test_refuses_pid_replay_wrong_order_short_block_and_mutated_argv(self):
        good=self.summary["samples"]
        for mut in (
            lambda v:v.pop(), lambda v:v.reverse() or v[0].update(index=0),
            lambda v:v[1].update(pid=v[0]["pid"]), lambda v:v[1].update(raw_sha256=v[0]["raw_sha256"]),
            lambda v:v[2].update(env_sha256="b"*64),lambda v:v[3].update(runtime="other valid Python version"),
            lambda v:v[2].update(argv_sha256="a"*64),lambda v:v[1].update(packed_chunks=3),
            lambda v:v[2].update(rows=16),lambda v:v[0].update(index=False),lambda v:v[1].update(arm="stock")):
            with self.subTest(mut=mut):
                bad=copy.deepcopy(good);mut(bad)
                with self.assertRaises(ValueError):m.check_block(bad)
        a=m.static_argv("stock")
        for bad in (a+("--ctx","1"), a[:-1]+("../other.json",), a[:-3]+("packed",)+a[-2:],list(a)):
            with self.assertRaises(ValueError):m.checked_argv(bad,"stock")

    def test_controller_rejects_mismatched_runtime_model_settings_prehit_or_rates(self):
        stock=self.raw["engine_record"];pid=stock["host_pack_arm"]["process_id"]
        changes=(("schema",None),("unix_time",True),("backend","vulkan"),("backend_arg",None),("device",[False]),("device",[0,1]),
                 ("model",{"name":m.MODEL,"path":"other"}),("ctx",33),("chunk",4),("kv","q4"),("mtp",1),
                 ("tg",2),("reps",True),("drafts",{"made":1,"accepted":0}),("results",[]))
        for k,v in changes:
            with self.subTest(k=k):
                bad=copy.deepcopy(stock);bad[k]=v
                with self.assertRaises(ValueError):m.fields(bad,"stock",pid)
        for k,v in (("schema","wrong"),("arm","packed"),("process_id",pid+1),("text_rows",True),("stock_chunks",3),("packed_chunks",1)):
            with self.subTest(k=k):
                bad=copy.deepcopy(stock);bad["host_pack_arm"][k]=v
                with self.assertRaises(ValueError):m.fields(bad,"stock",pid)
        for a,b in (("prefill_tok_s",float("nan")),("decode_tok_s",True),("decode_tok_s",-1)):
            bad=copy.deepcopy(stock);bad["results"][0][a]["mean"]=b
            with self.assertRaises(ValueError):m.fields(bad,"stock",pid)
        bad=copy.deepcopy(stock);bad["results"][0]["decode_tok_s"]["max"]=2
        with self.assertRaises(ValueError):m.fields(bad,"stock",pid)

    def test_observed_prompt_tokens_weights_exe_and_invocation_are_bound(self):
        r=self.raw["engine_record"];s=self.summary
        def verify(e):
            return m.observe(e,"stock",r["host_pack_arm"]["process_id"],m.static_argv("stock"),s["input_sha256"],
                             s["tokens_sha256"],s["staged_sha256"],s["env_sha256"],r["unix_time"],r["unix_time"])
        verify(self.raw)
        for k in ("input_sha256","weights_sha256","prompt_sha256","tokens_sha256","staged_sha256","exe","env_sha256","argv_sha256","flags","marker","runtime","test_values_not_measurements"):
            bad=copy.deepcopy(self.raw);bad["engine_record"]["synthetic_fixture"][k]=False
            with self.subTest(k=k):
                with self.assertRaises(ValueError):verify(bad)
        for k in ("schema","native_or_performance"):
            bad=copy.deepcopy(self.raw);bad[k]=None
            with self.assertRaises(ValueError):verify(bad)
        bad=copy.deepcopy(self.raw);bad["engine_record"]["unix_time"]-=1
        with self.assertRaises(ValueError):verify(bad)

    def test_rejects_schema_ambiguity_nonfinite_oversize_or_trailing_bytes(self):
        for raw in (b"",b"{}{}","\ud800".encode("utf-8","surrogatepass"),b'{"v":{"v":1,"v":2}}',b'[NaN]',
                    b'[1e309]',b'[18446744073709551616]',b"0"*65537):
            with self.subTest(raw=raw[:20]):
                with self.assertRaises(ValueError):m.read_json(raw)

    def test_changed_binary_path_digest_or_child_text_cannot_start(self):
        for attribute,value in (("EXE",Path(self.tmp.name)/"not-permitted"),("EXE_SHA","0"*64),("CHILD",m.CHILD+"\n")):
            out=Path(self.tmp.name)/("no-"+attribute)
            with self.subTest(attribute=attribute), patch.object(m,attribute,value), patch.object(m.subprocess,"Popen",side_effect=AssertionError("must fail before spawn")):
                with self.assertRaises(ValueError):m.run_fixture(out)
                self.assertFalse(out.exists())

    def test_existing_directory_and_linked_result_are_not_used(self):
        before=(self.root/"summary.json").read_bytes()
        with self.assertRaises(FileExistsError): m.run_fixture(self.root)
        self.assertEqual((self.root/"summary.json").read_bytes(),before)
        a=self.root/"owned_target";a.write_bytes(b'{}')
        h=self.root/"alias";os.link(a,h)
        with self.assertRaises(ValueError):m.private_raw(h)
        h.unlink();h.symlink_to(a)
        with self.assertRaises(OSError):m.private_raw(h)

if __name__=="__main__":unittest.main()
