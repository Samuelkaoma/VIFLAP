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

__all__ = ["GENESIS", "FileAuditLog", "canonical_json", "verify_log"]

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
    except (ValueError, KeyError, TypeError) as exc:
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
    return hashlib.sha256(
        (previous_hash + canonical_json(body)).encode("utf-8")
    ).hexdigest()


def _parse(line: bytes) -> dict[str, Any]:
    """Parse one line, raising ``ValueError`` for anything that is not an entry."""
    record = json.loads(line.decode("utf-8"))
    if not isinstance(record, dict):
        raise ValueError("not an object")
    return record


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


def _verify_chain(
    path: Path, head: _Head | None, max_bytes: int | None = None
) -> ChainVerification:
    """Recompute the chain from the genesis value and compare its end with ``head``.

    Reports the index of the first broken link rather than a bare boolean.
    An oversight body investigating a breach needs to know *where* the chain
    was altered: entries before that point are still trustworthy, and
    narrowing the window is most of the investigation.

    ``max_bytes`` stops at the size the log had when the check began, so entries
    being appended meanwhile are not mistaken for damage.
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
    unproven_at: int | None = None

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
                if record.get("sequence") != index + 1:
                    return broken(
                        index,
                        f"sequence number {record.get('sequence')} disagrees "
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
                    unproven_at = count
                if head is not None and count == head.sequence:
                    head_hash = stored

    if head is None:
        return ChainVerification(
            is_intact=True,
            n_entries=count,
            detail=(
                "all entries verify against genesis, but there is no recorded head "
                "to compare the end with, so this cannot show whether later entries "
                "were removed"
                if count
                else "log is empty"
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
    if unproven_at is not None:
        return ChainVerification(
            is_intact=True,
            n_entries=count,
            detail=(
                f"all entries verify against genesis, but at entry {unproven_at} the "
                f"record of where the log ended was missing, so entries removed just "
                f"before that point would not show"
            ),
        )
    return ChainVerification(
        is_intact=True,
        n_entries=count,
        detail="all entries verify against genesis, and the end agrees with the recorded head",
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

        Raises
        ------
        AuditIntegrityError
            If its last entry cannot be read, so nothing can follow it.

        A log that ends before its recorded head, or no longer carries the entry
        the head names, still opens. Whoever investigates needs to read it and
        :meth:`verify` it. It takes no new entries: :meth:`record` raises, so
        nothing that must be recorded can be done.
        """
        self._path = Path(path)
        self._head_path = Path(head_path) if head_path else default_head_path(self._path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._head_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._breach: AuditIntegrityError | None = None

        head = _read_head(self._head_path)
        #: What the head file should hold: whatever was last read from it or put there.
        self._recorded_head = head
        self._previous_hash, self._sequence, fragment = self._read_tail(head)
        if not self._takes_entries():
            return
        had_entries = self._sequence > 0
        if fragment:
            self._set_fragment_aside(fragment)
        if had_entries and head is None:
            self._record_own(_HEAD_MISSING, {"entries_found": self._sequence})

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
        except (KeyError, ValueError, TypeError) as exc:
            raise AuditIntegrityError(
                "the audit log's final entry is unreadable; the chain head "
                "cannot be established and appending would silently start a "
                "second chain",
                path=str(self._path),
            ) from exc

    def _set_fragment_aside(self, fragment: bytes) -> None:
        """Recover from a write the machine did not finish.

        ``record`` returns only once an entry is on disk, so a half-written line
        belongs to an operation nobody was told had been recorded. The bytes are
        kept in a file of their own, and the repair is itself an entry.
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
        self._record_own(
            "audit_tail_repaired",
            {
                "fragment_file": kept.name,
                "fragment_sha256": digest,
                "fragment_bytes": len(fragment),
            },
        )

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
            "actor_id": entry.actor_id,
            "actor_roles": list(entry.actor_roles),
            "action": entry.action,
            "case_reference": entry.case_reference,
            "parameters": dict(entry.parameters),
            "outcome": entry.outcome,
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
        result = _verify_chain(
            self._path, expected if breach is None else recorded_head, max_bytes=size
        )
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
        """
        page: deque[AuditRecord] = deque(maxlen=limit)
        for record in self._iter_records():
            if before_sequence is not None and (record.sequence or 0) >= before_sequence:
                break
            if case_reference and record.case_reference != case_reference:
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
            for line in handle:
                if not line.strip():
                    continue
                try:
                    payload = _parse(line)
                except ValueError:
                    continue
                yield AuditRecord(
                    timestamp=datetime.fromisoformat(payload["timestamp"]),
                    actor_id=payload["actor_id"],
                    actor_roles=tuple(payload.get("actor_roles", ())),
                    action=payload["action"],
                    case_reference=payload["case_reference"],
                    parameters=payload.get("parameters", {}),
                    outcome=payload.get("outcome", "ok"),
                    sequence=payload.get("sequence"),
                )
