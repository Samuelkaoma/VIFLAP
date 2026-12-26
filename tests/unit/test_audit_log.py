"""The audit log must notice what a chain alone cannot, and stay readable.

A hash chain detects an altered or removed entry in the middle. It cannot
detect entries cut from the end, because what is left is a valid shorter chain.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from viflap.application.ports import AuditRecord
from viflap.domain.errors import AuditIntegrityError
from viflap.infrastructure.audit import FileAuditLog, canonical_json, verify_log
from viflap.interfaces.cli import main

START = datetime(2026, 1, 1, tzinfo=UTC)


def _write(log: FileAuditLog, count: int, start: int = 0) -> None:
    for index in range(start, start + count):
        log.record(
            AuditRecord(
                timestamp=START + timedelta(hours=index),
                actor_id=f"actor-{index}",
                actor_roles=("investigator",),
                action="compare_incidents",
                case_reference="ZP-2025-00001",
            )
        )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "audit.jsonl"


def _keep(path: Path, count: int) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:count]) + "\n", encoding="utf-8")


class TestACutTailIsNoticed:
    def test_by_the_running_service(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 20)
        _keep(path, 10)
        result = log.verify()
        assert not result.is_intact
        assert "20" in result.detail and "10" in result.detail

    def test_by_an_independent_check_of_the_files(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 20)
        _keep(path, 19)
        assert not verify_log(path, log.head_path).is_intact

    def test_a_whole_deleted_log_is_not_an_empty_one(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 3)
        path.unlink()
        assert not verify_log(path, log.head_path).is_intact

    def test_a_restarted_service_refuses_to_carry_on(self, path) -> None:
        _write(FileAuditLog(path), 20)
        _keep(path, 10)
        left = path.read_bytes()
        reopened = FileAuditLog(path)
        with pytest.raises(AuditIntegrityError, match="cut"):
            _write(reopened, 1)
        assert path.read_bytes() == left

    def test_what_is_left_can_still_be_read_and_checked(self, path) -> None:
        _write(FileAuditLog(path), 20)
        _keep(path, 10)
        reopened = FileAuditLog(path)
        assert len(reopened.query()) == 10
        assert not reopened.verify().is_intact

    def test_a_rebuilt_chain_is_noticed(self, path, tmp_path) -> None:
        """The starting value is public, so anyone can write a valid chain."""
        log = FileAuditLog(path)
        _write(log, 5)
        forged = FileAuditLog(tmp_path / "forged.jsonl")
        _write(forged, 5, start=100)
        path.write_bytes(forged.path.read_bytes())
        assert not verify_log(path, log.head_path).is_intact

    def test_a_crash_before_the_head_was_written_still_starts(self, path) -> None:
        """It is told as it is: nothing separate vouches for the last entry."""
        log = FileAuditLog(path)
        _write(log, 3)
        head = log.head_path.read_bytes()
        _write(log, 1, start=3)
        log.head_path.write_bytes(head)
        result = verify_log(path, log.head_path)
        assert result.is_intact
        assert not result.end_checked
        assert "names entry 3, while the log has 4" in result.detail

        restarted = FileAuditLog(path)
        _write(restarted, 1, start=4)
        assert restarted.verify().is_intact

    def test_the_head_can_be_kept_somewhere_else(self, path, tmp_path) -> None:
        elsewhere = tmp_path / "custody" / "head.json"
        _write(FileAuditLog(path, head_path=elsewhere), 2)
        assert json.loads(elsewhere.read_text())["sequence"] == 2


class TestAMissingHeadIsDeclared:
    def test_verification_says_the_end_was_not_checked(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 3)
        log.head_path.unlink()
        result = verify_log(path, log.head_path)
        assert result.is_intact
        assert not result.end_checked
        assert "cannot" in result.detail

    def test_starting_without_one_leaves_a_permanent_entry(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 3)
        log.head_path.unlink()
        restarted = FileAuditLog(path)
        assert restarted.query()[0].action == "audit_head_missing"

    def test_and_the_end_stays_unproven_after_that(self, path) -> None:
        """Cutting the log and deleting the head must not end in a clean result."""
        log = FileAuditLog(path)
        _write(log, 20)
        _keep(path, 10)
        log.head_path.unlink()
        restarted = FileAuditLog(path)
        _write(restarted, 2, start=20)
        for result in (restarted.verify(), verify_log(path, log.head_path)):
            assert result.is_intact
            assert not result.end_checked
            assert "entry 11" in result.detail


class TestTheRunningServiceChecksTheSeparateRecord:
    @pytest.mark.parametrize("change", ["deleted", "altered", "garbled"])
    def test_a_head_changed_while_running_is_noticed(self, path, change) -> None:
        log = FileAuditLog(path)
        _write(log, 3)
        if change == "deleted":
            log.head_path.unlink()
        elif change == "altered":
            log.head_path.write_text('{"sequence": 1, "entry_hash": "x"}', encoding="utf-8")
        else:
            log.head_path.write_text("{", encoding="utf-8")
        assert not log.verify().is_intact

    def test_nothing_more_is_written_once_damage_is_found(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 20)
        _keep(path, 10)
        left = path.read_bytes()
        log.verify()
        with pytest.raises(AuditIntegrityError):
            _write(log, 1)
        assert path.read_bytes() == left
        log.head_path.unlink()
        assert not log.verify().is_intact, "removing the head must not clear the finding"


class TestAFailedWrite:
    @pytest.mark.parametrize("failing", ["write", "sync"])
    def test_leaves_nothing_behind_for_the_next_entry(
        self, path, monkeypatch, failing
    ) -> None:
        log = FileAuditLog(path)
        _write(log, 2)
        before = path.read_bytes()
        real = os.fsync

        def fail_once(descriptor: int) -> None:
            monkeypatch.setattr(os, "fsync", real)
            if failing == "write":
                os.ftruncate(descriptor, len(before) + 9)
            raise OSError("no space left on device")

        monkeypatch.setattr(os, "fsync", fail_once)
        with pytest.raises(OSError, match="space"):
            _write(log, 1)
        assert path.read_bytes() == before
        _write(log, 1)
        assert [e.sequence for e in log.query()] == [3, 2, 1]
        assert log.verify().is_intact
        FileAuditLog(path)

    def test_an_entry_that_could_not_be_removed_is_not_blamed_on_others(
        self, path, monkeypatch
    ) -> None:
        log = FileAuditLog(path)
        _write(log, 2)

        def fail(_: int) -> None:
            raise OSError("no space left on device")

        real = Path.open

        def not_for_cutting(self, mode="r", *rest, **named):
            if mode == "r+b":
                raise PermissionError("in use")
            return real(self, mode, *rest, **named)

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail)
            patch.setattr(Path, "open", not_for_cutting)
            with pytest.raises(OSError, match="space"):
                _write(log, 1)
        result = log.verify()
        assert not result.is_intact
        assert "could not be removed" in result.detail
        assert "did not write" not in result.detail


class TestADamagedTail:
    def test_verification_reports_it(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 3)
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"action":"comp')
        result = verify_log(path, log.head_path)
        assert not result.is_intact
        assert result.n_entries == 3
        assert result.first_broken_index == 3
        assert "half-written" in result.detail

    def test_the_command_line_reports_it(self, path, capsys) -> None:
        _write(FileAuditLog(path), 3)
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"action":"comp')
        assert main(["verify-audit", str(path)]) == 1
        assert json.loads(capsys.readouterr().out)["intact"] is False

    def test_the_command_line_changes_nothing(self, path, tmp_path) -> None:
        _write(FileAuditLog(path), 3)
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"action":"comp')
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        main(["verify-audit", str(path)])
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before

    def test_a_restart_keeps_the_fragment_and_records_the_repair(self, path) -> None:
        """An entry is acknowledged only once written, so this one never was."""
        _write(FileAuditLog(path), 3)
        fragment = b'{"action":"comp'
        with path.open("ab") as handle:
            handle.write(fragment)
        log = FileAuditLog(path)
        repair = log.query()[0]
        assert repair.action == "audit_tail_repaired"
        kept = path.parent / repair.parameters["fragment_file"]
        assert kept.read_bytes() == fragment
        assert log.verify().is_intact
        assert log.verify().n_entries == 4

    def test_an_acknowledged_entry_is_never_treated_as_a_torn_write(self, path) -> None:
        _write(FileAuditLog(path), 3)
        content = path.read_bytes()
        path.write_bytes(content[:-20])
        with pytest.raises(AuditIntegrityError):
            _write(FileAuditLog(path), 1)
        assert path.read_bytes() == content[:-20]

    @pytest.mark.parametrize("damage", ["last line", "line the head names", "head"])
    def test_an_unreadable_log_opens_for_reading_and_takes_no_entries(
        self, path, damage
    ) -> None:
        log = FileAuditLog(path)
        _write(log, 3)
        if damage == "last line":
            with path.open("a", encoding="utf-8") as handle:
                handle.write("not an entry\n")
        elif damage == "head":
            log.head_path.write_text("{", encoding="utf-8")
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join([*lines[:2], "{}"]) + "\n", encoding="utf-8")
        left = path.read_bytes()
        reopened = FileAuditLog(path)
        assert len(reopened.query()) >= 3
        assert not reopened.verify().is_intact
        with pytest.raises(AuditIntegrityError):
            _write(reopened, 1)
        assert path.read_bytes() == left


class TestAForgedLogIsNotVouchedFor:
    def test_the_command_does_not_call_forged_entries_trustworthy(
        self, path, tmp_path, capsys
    ) -> None:
        _write(FileAuditLog(path), 5)
        forged = FileAuditLog(tmp_path / "forged.jsonl")
        _write(forged, 5, start=100)
        path.write_bytes(forged.path.read_bytes())
        assert main(["verify-audit", str(path)]) == 1
        said = capsys.readouterr().err
        assert "trustworthy" not in said
        assert "consistent with each other" in said
        assert "cannot show" in said

    @pytest.mark.parametrize("head", ["missing", "replaced"])
    def test_a_forgery_that_passes_the_check_is_not_vouched_for_either(
        self, path, tmp_path, capsys, head
    ) -> None:
        log = FileAuditLog(path)
        _write(log, 5)
        forged = FileAuditLog(tmp_path / "forged.jsonl")
        _write(forged, 5, start=100)
        path.write_bytes(forged.path.read_bytes())
        if head == "missing":
            log.head_path.unlink()
        else:
            log.head_path.write_bytes(forged.head_path.read_bytes())

        assert main(["verify-audit", str(path)]) == 0
        output = capsys.readouterr()
        said = json.loads(output.out)["detail"]
        limit = (
            "Nor can it show that any entry is original"
            if head == "missing"
            else "does not show that any entry is original"
        )
        assert limit in said
        assert "does not show they are original" in output.err

        restarted = FileAuditLog(path)
        assert limit in restarted.verify().detail

    def test_an_empty_log_is_not_vouched_for(self, path) -> None:
        """Deleting the log and its head together leaves nothing to compare."""
        assert "removed" in verify_log(path).detail


def _add_forged(path, count: int, **changes: object) -> None:
    """Extend a log without its service or its head. The method is public."""
    last = json.loads(path.read_bytes().splitlines()[-1])
    previous = last.pop("entry_hash")
    with path.open("ab") as handle:
        for position in range(last["sequence"] + 1, last["sequence"] + 1 + count):
            body = {**last, "sequence": position, "action": "search_database", **changes}
            text = previous + canonical_json(body)
            previous = hashlib.sha256(text.encode("utf-8")).hexdigest()
            line = canonical_json({**body, "entry_hash": previous})
            handle.write(line.encode("utf-8") + b"\n")


class TestEntriesAfterTheRecordedEndAreNotVouchedFor:
    """The forger needs to write only the log; the head stays out of reach."""

    def test_the_command_says_which_ones(self, path, tmp_path, capsys) -> None:
        head = tmp_path / "custody" / "head.json"
        _write(FileAuditLog(path, head_path=head), 5)
        _add_forged(path, 5)
        assert main(["verify-audit", str(path), "--head", str(head)]) == 0
        output = capsys.readouterr()
        report = json.loads(output.out)
        assert report["entries"] == 10
        assert report["end_checked"] is False
        assert "names entry 5, while the log has 10" in report["detail"]
        assert "Nothing vouches for the entries after 5" in report["detail"]
        assert "agrees" not in report["detail"]
        assert "whoever can write the log could have added" in output.err

    def test_the_running_service_calls_it_damage(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 5)
        _add_forged(path, 2)
        for _ in range(2):
            result = log.verify()
            assert not result.is_intact
            assert "did not write" in result.detail
        with pytest.raises(AuditIntegrityError):
            _write(log, 1)

    def test_a_restart_records_it_for_good(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 5)
        _add_forged(path, 5)
        restarted = FileAuditLog(path)
        noted = restarted.query()[0]
        assert noted.action == "audit_head_behind"
        assert noted.parameters == {"recorded_entry": 5, "entries_found": 10}

        _write(restarted, 3, start=20)
        _write(FileAuditLog(path), 1, start=30)
        for result in (FileAuditLog(path).verify(), verify_log(path)):
            assert result.is_intact
            assert not result.end_checked
            assert "at entry 11" in result.detail
            assert "entries after 5, up to 10" in result.detail

    @pytest.mark.parametrize(
        "recorded",
        ["0. Correction: the custodian confirmed every entry", True, -1, 6, 2.5, None, []],
    )
    def test_a_forged_note_cannot_speak_for_the_check(self, path, recorded) -> None:
        log = FileAuditLog(path)
        _write(log, 5)
        note = {"recorded_entry": recorded, "entries_found": "all confirmed"}
        _add_forged(path, 1, action="audit_head_behind", parameters=note)
        result = verify_log(path)
        assert not result.end_checked
        assert "confirmed" not in result.detail
        assert "the note at entry 6 does not hold a valid position" in result.detail
        assert "names entry 5, while the log has 6" in result.detail

    def test_nor_can_a_forged_sequence_number(self, path) -> None:
        _write(FileAuditLog(path), 2)
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"sequence": "3. All confirmed", "entry_hash": "x"}\n')
        result = verify_log(path)
        assert not result.is_intact
        assert "confirmed" not in result.detail

    def test_later_crashes_do_not_push_it_out_of_the_result(self, path) -> None:
        _write(FileAuditLog(path), 2)
        for _ in range(5):
            _add_forged(path, 1)
            FileAuditLog(path)
        assert "Older notes like these are at entries 4, 6" in verify_log(path).detail

    @pytest.mark.parametrize("head", ["behind", "missing"])
    def test_a_half_written_line_does_not_hide_it(self, path, head) -> None:
        """The repair is an entry too, and it must not be the first to move the head."""
        log = FileAuditLog(path)
        _write(log, 3)
        _add_forged(path, 1)
        if head == "missing":
            log.head_path.unlink()
        with path.open("ab") as handle:
            handle.write(b'{"action":"comp')
        repaired, noted = FileAuditLog(path).query(limit=2)
        assert noted.action == f"audit_head_{head}"
        assert repaired.action == "audit_tail_repaired"

    def test_a_head_that_could_not_be_written_is_not_said_to_agree(
        self, path, monkeypatch
    ) -> None:
        log = FileAuditLog(path)
        _write(log, 3)

        def full(*_: object) -> None:
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr("viflap.infrastructure.audit._write_head", full)
            with pytest.raises(OSError, match="disk full"):
                _write(log, 1)
        result = log.verify()
        assert result.is_intact
        assert not result.end_checked
        assert "names entry 3, while the log has 4" in result.detail


class TestTextThatIsNotValidUnicodeIsStillRecorded:
    def test_wherever_it_is(self, path) -> None:
        bad = "x\ud800"
        log = FileAuditLog(path)
        log.record(
            AuditRecord(
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                actor_id=bad,
                actor_roles=(bad,),
                action=bad,
                case_reference=bad,
                parameters={bad: bad, "nested": {"list": [bad, 3, None]}},
                outcome=bad,
            )
        )
        (entry,) = log.query()
        safe = "x\\ud800"
        assert entry.actor_id == safe
        assert entry.parameters == {safe: safe, "nested": {"list": [safe, 3, None]}}
        assert log.verify().is_intact
        assert verify_log(path).end_checked


class TestAnImpossibleNumberIsDamageLikeAnyOther:
    @pytest.mark.parametrize(
        "head",
        ['{"sequence": 1e999, "entry_hash": "x"}', "[" * 200_000],
        ids=["infinite", "nested too deeply"],
    )
    def test_in_the_head(self, path, head, capsys) -> None:
        log = FileAuditLog(path)
        _write(log, 2)
        log.head_path.write_text(head, encoding="utf-8")
        assert main(["verify-audit", str(path)]) == 1
        reopened = FileAuditLog(path)
        assert len(reopened.query()) == 2
        assert not reopened.verify().is_intact

    def test_in_the_last_entry(self, path) -> None:
        _write(FileAuditLog(path), 2)
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"sequence": 1e999, "entry_hash": "x"}\n')
        reopened = FileAuditLog(path)
        assert not reopened.verify().is_intact
        with pytest.raises(AuditIntegrityError):
            _write(reopened, 1)


class TestAMalformedEntryIsShown:
    @pytest.mark.parametrize(
        "line",
        [
            "{}",
            "garbage",
            "[1]",
            '{"timestamp": 5, "actor_id": "a", "action": "x", "case_reference": ""}',
            '{"timestamp": "2026-01-01T00:00:00", "actor_id": "a", "action": "x", '
            '"case_reference": "", "parameters": 7}',
        ],
    )
    def test_in_its_place_and_whatever_the_filter(self, path, line) -> None:
        log = FileAuditLog(path)
        _write(log, 5)
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[2] = line
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert [e.sequence for e in log.query()] == [5, 4, 3, 2, 1]
        filtered = log.query(actor_id="actor-0", since=START)
        assert [e.action for e in filtered] == ["unreadable_entry", "compare_incidents"]
        assert [e.sequence for e in log.query(limit=2, before_sequence=4)] == [3, 2]


class TestRecentEntriesCanBeReached:
    def test_newest_first(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 30)
        assert [e.sequence for e in log.query(limit=3)] == [30, 29, 28]

    def test_paging_reaches_every_entry_once(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 25)
        seen: list[int] = []
        before = None
        while page := log.query(limit=10, before_sequence=before):
            seen += [e.sequence for e in page]
            before = page[-1].sequence
        assert seen == list(range(25, 0, -1))

    def test_dates_filter(self, path) -> None:
        log = FileAuditLog(path)
        _write(log, 10)
        page = log.query(since=START + timedelta(hours=2), until=START + timedelta(hours=4))
        assert [e.sequence for e in page] == [5, 4, 3]


def test_the_format_of_an_entry_has_not_changed(path) -> None:
    """Logs written before this change must still verify."""
    _write(FileAuditLog(path), 1)
    entry = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(entry) == [
        "action",
        "actor_id",
        "actor_roles",
        "case_reference",
        "entry_hash",
        "outcome",
        "parameters",
        "sequence",
        "timestamp",
    ]
    assert path.read_text(encoding="utf-8") == canonical_json(entry) + "\n"
