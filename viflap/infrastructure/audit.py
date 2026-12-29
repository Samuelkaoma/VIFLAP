"""Append-only, hash-chained audit log.

The proposal states the requirement plainly: an audit log the operator can edit
is not an audit log. This implementation makes editing *detectable*, which is
the strongest property software alone can provide — detection, not prevention.
Prevention requires the log to be held somewhere the operator cannot write, and
that is a deployment question this module supports rather than solves.

The chain
---------
Each entry carries the SHA-256 hash of its own canonical serialisation
concatenated with the previous entry's hash. Altering entry ``k`` changes its
hash, which breaks the link to entry ``k+1``, and so on to the end. An editor
must therefore recompute every subsequent hash, and if a hash from the tail has
been published or countersigned externally, even that fails.

What the chain does not see, and the recorded head
---------------------------------------------------
Entries cut from the *end* leave a shorter chain that verifies perfectly, and
the starting value is public, so anyone who can write the file can also write a
whole new chain. The chain alone detects neither.

So the position and hash of the latest entry are also kept in a second small
file, the *head*. A log that ends before the recorded head, or carries a
different hash there, does not verify. By default the head sits beside the log,
which catches accidents and careless edits. It catches a determined operator
only if it is kept where they cannot write: a different volume, machine or
custodian. ``head_path`` exists for that, and arranging it is a deployment
decision this module cannot make.

Three implementation details that a naive version gets wrong
-------------------------------------------------------------
**Canonical serialisation.** The hash is taken over a deterministic encoding —
sorted keys, no insertion-order dependence, fixed separators, explicit UTF-8.
Hashing ``json.dumps`` with default settings makes verification depend on
dictionary ordering, so a log written by one process can fail verification in
another for reasons having nothing to do with tampering. A verifier that raises
false alarms is a verifier that gets switched off.

**Appending is O(1).** The previous hash and sequence number are held in memory
and updated on write. Re-reading the file to find the tail on every append is
``O(n)`` per entry and ``O(n^2)`` over a session — which on a busy day means
audit writes come to dominate query latency, and the first proposal to "make
auditing optional for performance" follows shortly after.

**Writes are durable before they are acknowledged.** The file is flushed and
synced before ``record`` returns. An audit entry lost in a buffer when the
process dies is an unrecorded query, which is the one failure mode this
component exists to prevent.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from viflap.application.ports import AuditRecord, ChainVerification
from viflap.domain.errors import AuditIntegrityError

__all__ = [
    "GENESIS",
    "UNREADABLE_ENTRY",
    "FileAuditLog",
    "canonical_json",
    "verify_log",
]

#: Seed of the chain. A fixed, published value, so that the first entry's hash
#: is verifiable by anyone rather than depending on a secret.
GENESIS: str = hashlib.sha256(b"VIFLAP-AUDIT-CHAIN-v1").hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Deterministic JSON encoding, for hashing.

    Sorted keys, no whitespace, no ASCII escaping, and non-serialisable values
    coerced rather than raising. The coercion matters: an audit write must not
    fail because a caller put an unusual type in the parameters. Losing the
    entry is worse than recording a stringified value.
    """
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


#: Written when a log with entries is opened and nothing says where it should end.
#: From then on its end cannot be vouched for, however many entries follow.
_HEAD_MISSING = "audit_head_missing"

#: Written when a log is opened and goes on past the entry its head names. A crash
#: between writing an entry and its head does that, and so does someone who can
#: write the log and not the head. Nothing here can tell the two apart.
_HEAD_BEHIND = "audit_head_behind"

#: Stands in, when the log is read, for a line that is not an entry.
UNREADABLE_ENTRY = "unreadable_entry"


@dataclass(frozen=True, slots=True)
class _Head:
    """Where the log ended when it was last written."""

    sequence: int
    entry_hash: str


def default_head_path(log_path: Path) -> Path:
    return log_path.with_name(log_path.name + ".head")


def _read_head(path: Path) -> _Head | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return _Head(int(payload["sequence"]), str(payload["entry_hash"]))
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise AuditIntegrityError(
            "the recorded head of the audit log is unreadable", path=str(path)
        ) from exc


def _write_head(path: Path, head: _Head) -> None:
    """Replace the head in one step, so a crash leaves the old one or the new one."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(head)))
        handle.flush()
        os.fsync(handle.fileno())
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # Windows refuses while another process has the file open to read.
            if attempt == 4:
                raise
            time.sleep(0.02)


def _entry_hash(previous_hash: str, body: Mapping[str, Any]) -> str:
    # Text that is not valid Unicode is escaped, so that a check of a damaged log
    # reports the damage instead of failing on it.
    text = previous_hash + canonical_json(body)
    return hashlib.sha256(text.encode("utf-8", "backslashreplace")).hexdigest()


def _parse(line: bytes) -> dict[str, Any]:
    """Parse one line, raising ``ValueError`` for anything that is not an entry."""
    try:
        record = json.loads(line.decode("utf-8"))
    except RecursionError as exc:
        raise ValueError("nested too deeply") from exc
    if not isinstance(record, dict):
        raise ValueError("not an object")
    return record


def _readable(value: object) -> str:
    """Text that can be sent on, whatever a damaged log holds."""
    return str(value).encode("utf-8", "backslashreplace").decode("utf-8")


def _recordable(value: object) -> object:
    """The same value with all its text safe to write.

    JSON may carry half of a Unicode pair, which cannot be written as UTF-8. A
    caller who sent one could otherwise keep their own refusal out of the log.
    """
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, Mapping):
        return {_readable(key): _recordable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_recordable(item) for item in value]
    return _readable(value)


def _as_record(payload: Mapping[str, Any], position: int) -> AuditRecord:
    """Raises ``ValueError``, ``KeyError``, ``TypeError`` or ``AttributeError``."""
    timestamp = datetime.fromisoformat(payload["timestamp"])
    return AuditRecord(
        timestamp=timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=UTC),
        actor_id=_readable(payload["actor_id"]),
        actor_roles=tuple(_readable(role) for role in payload.get("actor_roles", ())),
        action=_readable(payload["action"]),
        case_reference=_readable(payload["case_reference"]),
        parameters={
            _readable(key): _readable(value) if isinstance(value, str) else value
            for key, value in payload.get("parameters", {}).items()
        },
        outcome=_readable(payload.get("outcome", "ok")),
        sequence=position,
    )


def verify_log(path: Path, head_path: Path | None = None) -> ChainVerification:
    """Verify a log from its files alone, changing nothing.

    For an oversight body. It needs no running service and never repairs what it
    finds, because the state of a damaged log is itself evidence.
    """
    try:
        head = _read_head(head_path or default_head_path(path))
    except AuditIntegrityError as exc:
        return ChainVerification(is_intact=False, n_entries=0, detail=exc.message)
    return _verify_chain(path, head)


#: Said with every pass that had nothing separate to compare the log with. Passing
#: means the entries fit together, and a forger's entries fit together too.
_NOT_SHOWN_ORIGINAL = (
    "Nor can it show that any entry is original: whoever can write the file can "
    "rebuild all of it"
)


#: How many gaps one result spells out.
_GAPS_SHOWN = 3


def _unvouched(recorded: object, found: object) -> str:
    return (
        f"Nothing vouches for the entries after {recorded}, up to {found}: a crash can "
        f"leave them so, and anyone who can write the log could have added them"
    )


def _verify_chain(
    path: Path, head: _Head | None, max_bytes: int | None = None, exact: bool = False
) -> ChainVerification:
    """Recompute the chain from the genesis value and compare its end with ``head``.

    Reports the index of the first broken link rather than a bare boolean, so an
    investigation knows where to start. The entries before that point are
    consistent with each other. That does not show they are original: the
    starting value is public, so whoever can write the file can rebuild all of
    them. Only a copy or a head they could not reach can show more. The same
    holds for a log that passes, so ``is_intact`` means consistent, not original.

    ``max_bytes`` stops at the size the log had when the check began, so entries
    being appended meanwhile are not mistaken for damage. ``exact`` is for a caller
    that knows ``head`` is the last entry written, so that anything after it came
    from somewhere else.
    """

    def broken(index: int, detail: str) -> ChainVerification:
        return ChainVerification(
            is_intact=False,
            n_entries=count,
            first_broken_index=index,
            detail=detail,
            end_checked=head is not None,
        )

    previous = GENESIS
    count = 0
    consumed = 0
    head_hash: str | None = None
    gaps: list[tuple[int, str]] = []

    if path.exists():
        with path.open("rb") as handle:
            for index, line in enumerate(handle):
                if max_bytes is not None and consumed >= max_bytes:
                    break
                consumed += len(line)
                if not line.strip():
                    continue
                try:
                    record = _parse(line)
                except ValueError:
                    if not line.endswith(b"\n"):
                        return broken(
                            index,
                            "the last entry is half-written; the entries before it verify",
                        )
                    return broken(index, "entry is not valid JSON")

                stored = record.pop("entry_hash", None)
                if stored is None:
                    return broken(index, "entry carries no hash")
                sequence = record.get("sequence")
                if sequence != index + 1:
                    stated = sequence if type(sequence) is int else "that is not a number"
                    return broken(
                        index,
                        f"sequence number {stated} disagrees "
                        f"with position {index + 1}; an entry has been "
                        f"removed or reordered",
                    )
                if _entry_hash(previous, record) != stored:
                    return broken(
                        index,
                        "recomputed hash differs from the stored hash; "
                        "this entry or one before it has been altered",
                    )
                previous = stored
                count += 1
                if record.get("action") == _HEAD_MISSING:
                    gaps.append(
                        (
                            count,
                            f"at entry {count} the record of where the log ended was "
                            f"missing, so entries removed just before that point would not "
                            f"show. {_NOT_SHOWN_ORIGINAL}",
                        )
                    )
                if record.get("action") == _HEAD_BEHIND:
                    noted = record.get("parameters")
                    recorded = (
                        noted.get("recorded_entry") if isinstance(noted, dict) else None
                    )
                    # Whoever forged the note chose its words. Only a position that is
                    # possible here is repeated; the note itself marks where it ends.
                    valid = type(recorded) is int and 0 <= recorded <= count - 2
                    gaps.append(
                        (
                            count,
                            f"at entry {count} the log was found to go on past its "
                            f"recorded head. "
                            + (
                                _unvouched(recorded, count - 1)
                                if valid
                                else f"But the note at entry {count} does not hold a "
                                f"valid position, so nothing vouches for any entry "
                                f"up to it"
                            ),
                        )
                    )
                if head is not None and count == head.sequence:
                    head_hash = stored

    if head is None:
        return ChainVerification(
            is_intact=True,
            n_entries=count,
            detail=(
                f"the entries are consistent with each other, but there is no recorded "
                f"head to compare the end with, so this cannot show whether later "
                f"entries were removed. {_NOT_SHOWN_ORIGINAL}"
                if count
                else "the log is empty, and would look the same if it had been removed "
                "together with its recorded head"
            ),
        )
    if count < head.sequence:
        return broken(
            count,
            f"the log ends at entry {count}, but {head.sequence} entries were "
            f"recorded; the end of the log has been cut",
        )
    if head.sequence and head_hash != head.entry_hash:
        return broken(
            head.sequence - 1,
            f"entry {head.sequence} is not the entry recorded there; the log has "
            f"been rewritten",
        )
    if count > head.sequence:
        if exact:
            return broken(
                head.sequence,
                f"the log has {count} entries, but this service did not write the ones "
                f"after {head.sequence}; something else added them",
            )
        gaps.append(
            (
                count,
                f"the recorded head names entry {head.sequence}, while the log has {count}. "
                f"{_unvouched(head.sequence, count)}",
            )
        )
    if gaps:
        # The newest are spelled out. The rest are named by position, never dropped,
        # so that later crashes cannot push a forgery out of the result.
        shown = ". Also, ".join(text for _, text in reversed(gaps[-_GAPS_SHOWN:]))
        older = ", ".join(str(position) for position, _ in gaps[:-_GAPS_SHOWN])
        return ChainVerification(
            is_intact=True,
            n_entries=count,
            detail=(
                f"the entries are consistent with each other, but {shown}"
                + (f". Older notes like these are at entries {older}" if older else "")
            ),
        )
    return ChainVerification(
        is_intact=True,
        n_entries=count,
        detail=(
            "the entries are consistent with each other, and the end agrees with the "
            "recorded head. This does not show that any entry is original if one person "
            "could write both files"
        ),
        end_checked=True,
    )


class FileAuditLog:
    """A hash-chained audit log backed by a JSON Lines file.

    Thread-safe. Concurrent appends from one process are serialised by a lock;
    concurrent appends from *several* processes would interleave and break the
    chain, so a deployment must write through a single process. That constraint
    is stated rather than defended against, because defending against it in the
    file system means a lock file, and a lock file introduces a failure mode
    (stale locks blocking all auditing) worse than the one it prevents.
    """

    def __init__(self, path: Path | str, head_path: Path | str | None = None) -> None:
        """Open a log, creating it if it does not exist.

        A damaged log still opens: one whose end was cut or cannot be read, or
        whose head is unreadable or names an entry it does not carry. Whoever
        investigates needs to read it and :meth:`verify` it. It takes no new
        entries: :meth:`record` raises, so nothing that must be recorded can be
        done.

        Opening checks the end only. Damage further back is found by
        :meth:`verify`, which reads the whole log.
        """
        self._path = Path(path)
        self._head_path = Path(head_path) if head_path else default_head_path(self._path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._head_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._breach: AuditIntegrityError | None = None

        head: _Head | None = None
        try:
            head = _read_head(self._head_path)
        except AuditIntegrityError as exc:
            self._breach = exc
        #: What the head file should hold: whatever was last read from it or put there.
        self._recorded_head = head
        self._previous_hash, self._sequence, fragment = GENESIS, 0, b""
        try:
            self._previous_hash, self._sequence, fragment = self._read_tail(head)
        except AuditIntegrityError as exc:
            self._breach = exc
        if not self._takes_entries():
            return
        # The first entry written from here on moves the head, and with it the only
        # sign that it was missing or behind. So that is noted before a repair is.
        repair = self._set_fragment_aside(fragment) if fragment else None
        found = self._sequence
        if found and head is None:
            self._record_own(_HEAD_MISSING, {"entries_found": found})
        elif head is not None and found > head.sequence:
            self._record_own(
                _HEAD_BEHIND, {"recorded_entry": head.sequence, "entries_found": found}
            )
        if repair:
            self._record_own("audit_tail_repaired", repair)

    def _takes_entries(self) -> bool:
        return self._breach is None

    @property
    def head_path(self) -> Path:
        """Where the position and hash of the latest entry are kept."""
        return self._head_path

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sequence(self) -> int:
        """Number of entries written."""
        return self._sequence

    def _read_tail(self, head: _Head | None) -> tuple[str, int, bytes]:
        """Recover the chain head once, at construction.

        Returns the last hash and sequence number, and any half-written line
        after them.
        """
        last = b""
        at_head: str | None = None
        fragment = b""
        if self._path.exists():
            with self._path.open("rb") as handle:
                for index, line in enumerate(handle):
                    if not line.strip():
                        continue
                    if not line.endswith(b"\n") and not self._is_entry(line):
                        fragment = line
                        break
                    last = line
                    if head is not None and index + 1 == head.sequence:
                        at_head = self._read_entry(line)[0]

        entry_hash, sequence = self._read_entry(last) if last else (GENESIS, 0)
        if head is not None:
            if sequence < head.sequence:
                self._breach = AuditIntegrityError(
                    "the end of the audit log has been cut; it ends before the last "
                    "entry known to have been written",
                    path=str(self._path),
                    last_entry=sequence,
                    recorded_head=head.sequence,
                )
            elif head.sequence and at_head != head.entry_hash:
                self._breach = AuditIntegrityError(
                    "the audit log has been rewritten; it does not carry the entry "
                    "its recorded head names",
                    path=str(self._path),
                    recorded_head=head.sequence,
                )
        if self._breach is None and last and not last.endswith(b"\n"):
            # The whole entry reached the disk and only its line ending did not.
            self._append(b"\n")
        return entry_hash, sequence, fragment

    @staticmethod
    def _is_entry(line: bytes) -> bool:
        try:
            return "entry_hash" in _parse(line)
        except ValueError:
            return False

    def _read_entry(self, line: bytes) -> tuple[str, int]:
        try:
            record = _parse(line)
            return str(record["entry_hash"]), int(record["sequence"])
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise AuditIntegrityError(
                "an entry needed to continue the audit log is unreadable, and "
                "appending would silently start a second chain",
                path=str(self._path),
            ) from exc

    def _set_fragment_aside(self, fragment: bytes) -> dict[str, Any]:
        """Recover from a write the machine did not finish.

        ``record`` returns only once an entry is on disk, so a half-written line
        belongs to an operation nobody was told had been recorded. The bytes are
        kept in a file of their own. Returns what the entry about the repair says.
        """
        digest = hashlib.sha256(fragment).hexdigest()
        kept = self._path.with_name(f"{self._path.name}.fragment-{digest[:12]}")
        with kept.open("wb") as handle:
            handle.write(fragment)
            handle.flush()
            os.fsync(handle.fileno())
        with self._path.open("r+b") as handle:
            handle.truncate(self._path.stat().st_size - len(fragment))
            handle.flush()
            os.fsync(handle.fileno())
        return {
            "fragment_file": kept.name,
            "fragment_sha256": digest,
            "fragment_bytes": len(fragment),
        }

    def _record_own(self, action: str, parameters: Mapping[str, Any]) -> None:
        """Record something the log did itself, not something a person asked for."""
        self.record(
            AuditRecord(
                timestamp=datetime.now(UTC),
                actor_id="audit-log",
                actor_roles=(),
                action=action,
                case_reference="",
                parameters=parameters,
            )
        )

    def _append(self, data: bytes) -> None:
        size = self._path.stat().st_size if self._path.exists() else 0
        try:
            with self._path.open("ab") as handle:
                handle.write(data)
                handle.flush()
                # fsync, not just flush: flush moves the bytes to the operating
                # system, fsync moves them to the disk. A power loss between the
                # two loses the entry while the caller believes it recorded.
                os.fsync(handle.fileno())
        except BaseException:
            self._undo_append(size)
            raise

    def _undo_append(self, size: int) -> None:
        """Remove what a failed write left behind.

        The caller is told that the entry was not recorded. Left in place, its
        bytes would run into the next entry and break the chain there.
        """
        try:
            if self._path.exists():
                with self._path.open("r+b") as handle:
                    handle.truncate(size)
                    handle.flush()
                    os.fsync(handle.fileno())
        except OSError:
            self._breach = AuditIntegrityError(
                "an entry could not be written to the audit log, and what was left "
                "of it could not be removed",
                path=str(self._path),
            )

    def record(self, entry: AuditRecord) -> str:
        """Append an entry and return its hash.

        Raises
        ------
        AuditIntegrityError
            If the log was found damaged, when it was opened or by
            :meth:`verify`. Writing on would bury the evidence of that.
        """
        with self._lock:
            if self._breach is not None:
                raise self._breach
            sequence = self._sequence + 1
            body = self._body(entry, sequence)
            entry_hash = _entry_hash(self._previous_hash, body)
            line = canonical_json({**body, "entry_hash": entry_hash})
            self._append(line.encode("utf-8") + b"\n")

            self._previous_hash = entry_hash
            self._sequence = sequence
            head = _Head(sequence, entry_hash)
            _write_head(self._head_path, head)
            self._recorded_head = head
            return entry_hash

    @staticmethod
    def _body(entry: AuditRecord, sequence: int) -> dict[str, Any]:
        timestamp = entry.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        return {
            "sequence": sequence,
            "timestamp": timestamp.astimezone(UTC).isoformat(),
            "actor_id": _readable(entry.actor_id),
            "actor_roles": [_readable(role) for role in entry.actor_roles],
            "action": _readable(entry.action),
            "case_reference": _readable(entry.case_reference),
            "parameters": _recordable(entry.parameters),
            "outcome": _readable(entry.outcome),
        }

    def verify(self) -> ChainVerification:
        """Recompute the whole chain and check where it ends.

        The end is compared with what this service last wrote *and* with the head
        file, so removing or altering either one shows. Once damage is found the
        log takes no more entries, and the finding stays until someone restarts the
        service on a log that holds together.
        """
        with self._lock:
            breach = self._breach
            expected = _Head(self._sequence, self._previous_hash)
            recorded_head = self._recorded_head
            size = self._path.stat().st_size if self._path.exists() else 0
            try:
                on_disk = _read_head(self._head_path)
                problem = ""
            except AuditIntegrityError as exc:
                on_disk, problem = None, exc.message
        if not problem and on_disk != recorded_head:
            problem = "the separate record of where the log ends was removed or changed"

        # A damaged log is held to what was recorded, not to what is left of it.
        # Otherwise this service knows every entry it wrote, so any other is damage.
        result = _verify_chain(
            self._path,
            expected if breach is None else recorded_head,
            max_bytes=size,
            exact=breach is None,
        )
        if result.is_intact and breach is None and recorded_head != expected:
            # The last head could not be written, so the file does not vouch for the end.
            result = _verify_chain(self._path, recorded_head, max_bytes=size)
        if result.is_intact and (breach is not None or problem):
            result = ChainVerification(
                is_intact=False,
                n_entries=result.n_entries,
                detail=breach.message if breach is not None else problem,
            )
        if not result.is_intact:
            with self._lock:
                self._breach = self._breach or AuditIntegrityError(
                    result.detail, path=str(self._path)
                )
        return result

    def query(
        self,
        case_reference: str | None = None,
        actor_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
        before_sequence: int | None = None,
    ) -> Sequence[AuditRecord]:
        """Entries matching the given filters, newest first.

        Newest first, because what an auditor most needs is what just happened,
        and one search writes an entry per candidate. Streams the file and keeps
        only one page. An audit log retained for seven years does not fit
        comfortably in memory, and a query that exhausts memory takes the
        auditing capability down with it.

        A case filter also finds refused requests that only *claimed* that case.
        An entry that cannot be read is returned in its place as
        ``unreadable_entry``, whatever the filter, because nobody can say whether
        it would have passed.
        """
        page: deque[AuditRecord] = deque(maxlen=limit)
        for record in self._iter_records():
            if before_sequence is not None and (record.sequence or 0) >= before_sequence:
                break
            if record.action == UNREADABLE_ENTRY:
                page.append(record)
                continue
            if case_reference and case_reference not in (
                record.case_reference,
                record.parameters.get("claimed_case"),
            ):
                continue
            if actor_id and record.actor_id != actor_id:
                continue
            if since and record.timestamp < since:
                continue
            if until and record.timestamp > until:
                continue
            page.append(record)
        return list(reversed(page))

    def _iter_records(self) -> Iterator[AuditRecord]:
        if not self._path.exists():
            return
        with self._path.open("rb") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                try:
                    yield _as_record(_parse(line), index + 1)
                except (ValueError, KeyError, TypeError, AttributeError):
                    yield AuditRecord(
                        timestamp=datetime.min.replace(tzinfo=UTC),
                        actor_id="",
                        actor_roles=(),
                        action=UNREADABLE_ENTRY,
                        case_reference="",
                        parameters={"bytes": len(line)},
                        outcome="unreadable",
                        sequence=index + 1,
                    )
