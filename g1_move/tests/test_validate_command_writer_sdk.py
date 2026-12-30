"""SDK validation harness tests use local message/CRC doubles only."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "sdk_writer_validation", Path(__file__).resolve().parents[1] / "tools/validate_command_writer_sdk.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


class Command:
    def __init__(self):
        self.mode_pr, self.mode_machine, self.crc = 0, 0, 0
        self.reserve = [0, 0, 0, 0]
        self.motor_cmd = [SimpleNamespace(q=0., dq=0., tau=0., kp=0., kd=0., mode=0,
                                         reserve=[0]) for _ in range(35)]
    def serialize(self):
        fields = dict(self.__dict__)
        fields["motor_cmd"] = [dict(m.__dict__) for m in self.motor_cmd]
        return json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()


class CRC:
    def Crc(self, cmd):
        before = cmd.crc
        try:
            cmd.crc = 0
            return sum(cmd.serialize())
        finally:
            cmd.crc = before


def test_cli_runs_four_timed_cases_and_validates_bytes_with_fake_sdk(monkeypatch, capsys):
    for name in ["unitree_sdk2py", "unitree_sdk2py.utils", "unitree_sdk2py.utils.crc",
                 "unitree_sdk2py.idl", "unitree_sdk2py.idl.default"]:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["unitree_sdk2py.utils.crc"].CRC = CRC
    sys.modules["unitree_sdk2py.idl.default"].unitree_hg_msg_dds__LowCmd_ = Command
    assert validation.main(["--backend", str(validation.BACKEND), "--duration", ".1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"]
    assert report["network_publishing"] is False
    assert report["dds_initialized"] is False
    assert len(report["cases"]) == 4
    for case in report["cases"]:
        assert case["write_count"] > 0
        if case["variant"] == "snapshot":
            assert case["frame_validation"]["passed"]
            assert case["frame_validation"]["checked_frame_count"] == case["write_count"]
        if case["workload"] == "updates_100hz":
            assert case["update_count"] > 0


def test_full_byte_validation_detects_mutation_and_loss_of_reserved_fields():
    template = validation.make_template(Command)
    frame = copy.deepcopy(template)
    frame.crc = CRC().Crc(frame)
    raw = frame.serialize()
    correct = validation.validate_frames([(raw, frame)], template, {0: (0., 0.)}, CRC)
    assert correct["passed"]
    frame.motor_cmd[34].reserve[0] = 99999
    mutated = validation.validate_frames([(raw, frame)], template, {0: (0., 0.)}, CRC)
    assert not mutated["passed"]
    assert "deepcopy_original_sdk_crc_full_bytes_mismatch" in mutated["first_mismatches"][0]["reasons"]
    frame.crc = CRC().Crc(frame)
    lost_field = validation.validate_frames([(frame.serialize(), frame)], template, {0: (0., 0.)}, CRC)
    assert not lost_field["passed"]
    assert "template_all_fields_full_bytes_mismatch" in lost_field["first_mismatches"][0]["reasons"]
