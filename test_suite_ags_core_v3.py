
def _ags_close_sqlite_handles(target=None) -> None:
    import gc, sqlite3
    if target is not None:
        for attr in ("close", "shutdown"):
            fn = getattr(target, attr, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
    gc.collect()
    for obj in list(gc.get_objects()):
        if isinstance(obj, (sqlite3.Connection, sqlite3.Cursor)):
            try:
                obj.close()
            except Exception:
                pass
    gc.collect()

import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ags_core_system_v3_hardened as v3


class TestAGsCoreV3Hardened(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_tokenizer_round_trip(self):
        tok = v3.CharTokenizer().fit("AGs-Core v3.0 12345")
        s = "AGs-Core 3"
        self.assertEqual(tok.decode(tok.encode(s)), s)

    def test_agspgt_context_truncation_no_index_error(self):
        model = v3.AGsGPT(vocab_size=32, d=16, h=4, n_layers=1, ctx=16)
        idx = torch.randint(0, 32, (2, 25))  # T=25 > ctx=16
        targets = torch.randint(0, 32, (2, 25))
        logits, loss = model(idx, targets=targets)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertFalse(torch.isnan(logits).any())
        self.assertTrue(torch.isfinite(loss))

    def test_attention_invalid_heads_raises(self):
        with self.assertRaises(ValueError):
            v3.CausalSelfAttention(d=15, h=4, ctx=16)

    def test_quantum_lora_freezes_base_and_reproducible(self):
        lin = torch.nn.Linear(8, 8)
        ql = v3.QuantumLoRALinear(lin, rank=4, alpha=8)
        self.assertFalse(ql.base.weight.requires_grad)
        self.assertTrue(ql.A.requires_grad)
        self.assertTrue(ql.B.requires_grad)
        x = torch.randn(2, 4, 8)
        y1 = ql(x)
        y2 = ql(x)
        self.assertTrue(torch.allclose(y1, y2))
        self.assertFalse(torch.isnan(y1).any())

    def test_physical_tools_upper_clamps(self):
        self.assertIn("32 Qubits", v3.PhysicalToolsQuantumProtected.iqm_he3_qpu(128))
        self.assertIn("POWER CAP ACTIVO", v3.PhysicalToolsQuantumProtected.zero_a_vqe(2500.0))
        self.assertIn("THERMAL CLAMP ACTIVO", v3.PhysicalToolsQuantumProtected.d3he_tokamak_qpe(450.0, 5.0, 100.0))
        self.assertIn("VOLTAGE REGULATOR ACTIVO", v3.PhysicalToolsQuantumProtected.mei_rit_yodo(12.0, 1.2))
        self.assertIn("BANDWIDTH EXPANSION ACTIVA", v3.PhysicalToolsQuantumProtected.q_matrix_zeeman(500.0, 1.0))
        self.assertIn("MEDICAL SAFETY CLAMP ACTIVO", v3.PhysicalToolsQuantumProtected.neuroglyq_tdcs(0.85, 35.0))
        self.assertIn("GRID BALANCING ACTIVO", v3.PhysicalToolsQuantumProtected.ecosistema_qaoa(5000.0))

    def test_physical_tools_reject_nan_inf_and_negatives(self):
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.zero_a_vqe(-100.0)
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.zero_a_vqe(float("nan"))
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.zero_a_vqe(float("inf"))
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.d3he_tokamak_qpe(150.0, 5.0, -10.0)
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.d3he_tokamak_qpe(float("nan"), 5.0, 100.0)
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.mei_rit_yodo(-1.0, 1.2)
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.q_matrix_zeeman(500.0, float("nan"))
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.neuroglyq_tdcs(-0.5, 35.0)
        with self.assertRaises(ValueError):
            v3.PhysicalToolsQuantumProtected.ecosistema_qaoa(-500.0)

    def test_orchestrator_parses_numbers_and_persists_rag(self):
        import gc, os, shutil, tempfile
        td = tempfile.mkdtemp()
        orch = None
        try:
            db = os.path.join(td, "mem.sqlite")
            orch = v3.Orchestratorv3(db_path=db)
            out = orch.handle_plan("amoniaco zero_a con 250 MW; yodo mei_rit con 2.0 kV")
            self.assertIn("Power=250.0 MW", out)
            self.assertIn("V=2.0 kV", out)
            ctx = orch.memory.retrieve_context("amoniaco 250")
            self.assertIn("250.0 MW", ctx)
        finally:
            mem = getattr(orch, "memory", None)
            if mem is not None and callable(getattr(mem, "close", None)):
                try:
                    mem.close()
                except Exception:
                    pass
            _ags_close_sqlite_handles(orch)
            orch = None
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)
if __name__ == "__main__":
    unittest.main(verbosity=2)
