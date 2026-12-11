//! Dabi Engine command/transaction contracts (Tier 2): typed command
//! registry + transaction journal, v1 foundation (spec §5 "Universal
//! command and transaction model").
//!
//! This crate is the standalone contract layer the editor journal
//! (`dabi_editor::UndoJournal`, an ad-hoc before/after-value journal)
//! will migrate onto later; it is **not yet integrated** into the
//! editor. Commands are generic over the document type via
//! `&mut dyn std::any::Any`: a command downcasts the document to its
//! own concrete type as the first step of `apply`/`revert` (see
//! [`doc_mut`]), so the journal itself stays document-agnostic.
//!
//! # Semantics (v1, decided and documented)
//!
//! - **Pipeline.** [`CommandJournal::execute`] is spec §5's authoring
//!   pipeline sliced to what v1 implements: check the journal is not
//!   broken -> check the transaction's base revision against the
//!   journal revision (stale conflicts apply nothing) -> apply each
//!   command in order under a [`CommandContext`] carrying the base
//!   revision and the caller's [`Permission`] -> on success bump the
//!   revision, push the transaction on the undo stack, clear redo,
//!   and return a [`TransactionReceipt`] (the audit record).
//!   Schema/target validation, prospective-diff computation, and
//!   domain-invariant validation are **not** separate journal steps
//!   in v1: they are each command's own responsibility inside
//!   `apply` (before it mutates), and there is no true staging copy —
//!   the document passed in is mutated in place during `apply`.
//! - **Atomicity on execute.** If command `i` fails, commands
//!   `i-1 ..= 0` are reverted in reverse order under the same
//!   context. If every revert succeeds the document is back to its
//!   pre-transaction state and the journal (stacks + revision) is
//!   unchanged: [`CommandError::ApplyFailed`]. This is compensation,
//!   not staging — a command that touches external state (files,
//!   GPU uploads, network) cannot be made atomic this way, and v1
//!   makes no attempt: side-effecting commands must stage and
//!   compensate explicitly themselves (future slice; spec §5).
//! - **Broken-journal policy (honest failure).** If a compensating
//!   revert fails during `execute`, if any revert fails during
//!   `undo`, or if any apply fails during `redo`, the journal marks
//!   itself broken ([`CommandJournal::is_broken`]) and returns an
//!   error. The transaction being undone/redone is **consumed**
//!   (dropped, never restored to a stack): the document may be
//!   partially mutated (no fake atomicity) and its exact state is
//!   whatever the successful steps left behind. A broken journal
//!   refuses every further `execute`/`undo`/`redo` with
//!   [`CommandError::JournalBroken`] and must be recreated by the
//!   caller (e.g. by reloading the document).
//! - **Revisions.** Every successful commit — `execute`, `undo`, and
//!   `redo`, including empty transactions — increments the revision
//!   by exactly one via `wrapping_add` (wrap at `u64::MAX` is
//!   documented, not special-cased; a wrapped revision can alias an
//!   old base revision, an accepted v1 limitation shared by
//!   `u32` id counters below). An empty transaction still commits:
//!   revision +1, empty receipt, one undo entry whose undo/redo are
//!   no-ops on the document but still bump the revision.
//! - **Bounded history.** The undo stack is bounded by the `limit`
//!   given to [`CommandJournal::new`]: recording past it evicts the
//!   oldest entry (`remove(0)`, O(limit) — acceptable for editor-scale
//!   histories, as in `dabi_editor::UndoJournal`). `limit == 0`
//!   means **unbounded** (documented sentinel, teeth: `0` does not
//!   mean "retain nothing" here, unlike the editor journal).
//!   `execute` clears the redo stack; undo/redo only move entries
//!   between stacks, so `undo_depth + redo_depth` never exceeds the
//!   bound once `execute` has enforced it.
//! - **Permissions.** `execute` takes the caller's [`Permission`]
//!   and puts it in the context; a mutating command must call
//!   [`CommandContext::ensure_write`] before mutating. `undo`/`redo`
//!   always run under [`Permission::Write`]: permission gating
//!   happened at original `execute` time, and undoing a read-only
//!   transaction is a no-op in practice because such a transaction
//!   could only have committed read-only (non-mutating) commands.
//! - **Registry ids.** [`CommandRegistry`] owns two independent
//!   wrapping sequences, both starting at `0`: registration ids
//!   returned by `register` (one per successful registration, in
//!   registration order) and envelope ids stamped by `create` (one
//!   per successful creation). Failed registrations/creations
//!   consume neither sequence. Both wrap at `u32::MAX` (documented).
//!
//! # Limitations (v1)
//!
//! No diff/invariant/staging phase, no file/GPU/external side-effect
//! handling, no persistence or crash recovery (the journal is
//! in-memory only), no editor integration, and `Any`-downcast
//! ergonomics are deliberately plain: commands return `Err(String)`
//! messages, so typed helpers like [`doc_downcast`] are mapped with
//! `.map_err(|e| e.to_string())` at the call site.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use thiserror::Error;

/// Identity of a registered command factory or of one created
/// command envelope (see the crate docs on the two id sequences).
/// Sequential from `0`, wrapping at `u32::MAX`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CommandId(
    /// The raw sequential counter value.
    pub u32,
);

/// Monotonic document/world revision owned by a [`CommandJournal`]:
/// `0` at creation, +1 (wrapping) per successful commit. A
/// transaction is only accepted when its base revision equals the
/// journal's current revision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorldRevision(
    /// The raw revision counter value.
    pub u64,
);

/// What a caller is permitted to do to the document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Permission {
    /// Read-only: commands must not mutate (enforced via
    /// [`CommandContext::ensure_write`]).
    #[default]
    ReadOnly,
    /// Write: mutation permitted.
    Write,
}

impl Permission {
    /// Whether this permission allows mutation.
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(self, Self::Write)
    }

    /// Whether this permission forbids mutation.
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::ReadOnly)
    }
}

/// Per-commit context handed to every command in a transaction:
/// the revision the transaction is based on (or, for undo/redo, the
/// journal revision at the moment of the operation) and the
/// caller's permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandContext {
    /// Revision the running transaction is based on.
    pub revision: WorldRevision,
    /// Permission granted to this execution.
    pub permission: Permission,
}

impl CommandContext {
    /// Gate a mutation: `Err(CommandError::PermissionDenied)` under
    /// [`Permission::ReadOnly`]. Commands in the `Err(String)`
    /// [`DynCommand`] contract map it with
    /// `.map_err(|e| e.to_string())?` (display text begins
    /// "permission denied").
    pub fn ensure_write(&self) -> Result<(), CommandError> {
        if self.permission.is_write() {
            Ok(())
        } else {
            Err(CommandError::PermissionDenied)
        }
    }
}

/// One command against a document of (to the journal) unknown type.
///
/// `apply`/`revert` return `Err(message)` with a command-local
/// message; the journal wraps it into [`CommandError::ApplyFailed`]
/// (execute/redo) or [`CommandError::RollbackFailed`] (undo, and
/// failed compensation during execute). Implementations are
/// expected to downcast the document first (see [`doc_mut`]),
/// check [`CommandContext::ensure_write`] before mutating, and
/// make `revert` the exact inverse of a successful `apply` —
/// atomicity of a failed transaction depends on it.
pub trait DynCommand: Send {
    /// Stable human-readable command name (receipts, diagnostics).
    fn name(&self) -> &str;

    /// Mutate `doc` (downcast to the command's document type).
    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String>;

    /// Undo a previous successful `apply` of this command instance.
    fn revert(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String>;
}

/// Downcast `doc` to the command's document type for the
/// `Err(String)` [`DynCommand`] contract. The error message begins
/// "wrong document type:" and names the expected type.
pub fn doc_mut<T: 'static>(doc: &mut dyn Any) -> Result<&mut T, String> {
    doc.downcast_mut::<T>().ok_or_else(|| {
        format!(
            "wrong document type: expected {}",
            std::any::type_name::<T>()
        )
    })
}

/// Downcast `doc` to the command's document type for callers
/// keeping the typed [`CommandError`] (e.g. commands that surface
/// [`CommandError::WrongDocumentType`] directly outside the
/// `Err(String)` journal contract).
pub fn doc_downcast<T: 'static>(doc: &mut dyn Any) -> Result<&mut T, CommandError> {
    doc.downcast_mut::<T>()
        .ok_or(CommandError::WrongDocumentType)
}

/// Stamp put on one created command instance by
/// [`CommandRegistry::create`]: who it is, what it is, and the
/// revision it was created against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandEnvelope {
    /// Sequential envelope id (registry `create` sequence).
    pub id: CommandId,
    /// Registered command name that produced the instance.
    pub name: String,
    /// Base revision supplied at creation time.
    pub base_revision: WorldRevision,
}

/// An ordered bundle of commands committed (or compensated)
/// together under one base revision, with a human label for
/// history UI and receipts.
pub struct Transaction {
    /// Human-readable label (history panels, receipts).
    pub label: String,
    /// Revision the transaction must be based on to execute.
    pub base_revision: WorldRevision,
    commands: Vec<Box<dyn DynCommand>>,
}

impl Transaction {
    /// Start an empty transaction labelled `label`, based on
    /// `base_revision`.
    pub fn new(label: impl Into<String>, base_revision: WorldRevision) -> Self {
        Self {
            label: label.into(),
            base_revision,
            commands: Vec::new(),
        }
    }

    /// Builder step: append `cmd` to the command list.
    #[must_use]
    pub fn push(mut self, cmd: Box<dyn DynCommand>) -> Self {
        self.commands.push(cmd);
        self
    }

    /// Number of commands in the transaction.
    #[must_use]
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Whether the transaction has no commands (still committable:
    /// see the crate docs on empty transactions).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Command names in application order.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.commands.iter().map(|cmd| cmd.name()).collect()
    }
}

/// Audit record of one successful commit (`execute`, `undo`, or
/// `redo`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransactionReceipt {
    /// Label of the transaction that committed.
    pub label: String,
    /// Journal revision before the commit.
    pub revision_before: WorldRevision,
    /// Journal revision after the commit (`before + 1`, wrapping).
    pub revision_after: WorldRevision,
    /// Number of commands applied (or reverted, for undo).
    pub applied: usize,
    /// Command names in application order.
    pub command_names: Vec<String>,
}

/// Errors from the registry and journal. `ApplyFailed` /
/// `RollbackFailed` are produced by the journal wrapping
/// command-local `Err(String)` messages (see [`DynCommand`]);
/// `JournalBroken` means the journal recorded an uncompensable
/// failure and refuses all further work (see the crate docs).
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CommandError {
    /// Transaction base revision != journal revision; nothing applied.
    #[error("stale revision: transaction base {base} != current {current}")]
    StaleRevision {
        /// Base revision carried by the rejected transaction.
        base: u64,
        /// Journal revision at rejection time.
        current: u64,
    },
    /// A mutating command ran under [`Permission::ReadOnly`].
    #[error("permission denied: write access required")]
    PermissionDenied,
    /// A command was applied to a document of the wrong type
    /// (typed surface; the journal wraps the same condition as an
    /// `ApplyFailed` message via [`doc_mut`]).
    #[error("wrong document type")]
    WrongDocumentType,
    /// Command `index` failed with `message`. From `execute` the
    /// applied prefix was fully reverted (journal unchanged); from
    /// `redo` the journal is additionally broken (see crate docs).
    #[error("apply failed at index {index} ({command}): {message}")]
    ApplyFailed {
        /// Index of the failing command within its transaction.
        index: usize,
        /// Name of the failing command.
        command: String,
        /// Command-local error message.
        message: String,
    },
    /// The command at `index` could not be reverted (failed
    /// compensation in `execute`, or a failing revert in `undo`);
    /// the journal is broken and the document may be partially
    /// mutated.
    #[error("rollback failed at index {index}; journal is broken and must be recreated")]
    RollbackFailed {
        /// Index of the command whose revert failed.
        index: usize,
    },
    /// `create` was asked for a name that was never registered.
    #[error("unknown command: {0}")]
    UnknownCommand(String),
    /// `register` was given a name that is already registered.
    #[error("duplicate command: {0}")]
    DuplicateCommand(String),
    /// `register` was given an empty name.
    #[error("invalid command name: name must not be empty")]
    InvalidName,
    /// The journal previously hit an uncompensable failure and
    /// refuses all further operations until recreated.
    #[error("journal is broken and must be recreated")]
    JournalBroken,
}

/// Bounded undo/redo journal over transactions (spec §5: bounded
/// history, revision safety, audit receipts). Owns the current
/// [`WorldRevision`]; the document itself is passed to each
/// operation as `&mut dyn Any` and is never stored.
pub struct CommandJournal {
    revision: WorldRevision,
    undo_stack: Vec<Transaction>,
    redo_stack: Vec<Transaction>,
    /// `0` = unbounded (see crate docs).
    limit: usize,
    broken: bool,
}

impl CommandJournal {
    /// Fresh journal at revision `0` retaining at most `limit`
    /// undo entries (`0` = unbounded; see the crate docs for the
    /// sentinel and the eviction policy).
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            revision: WorldRevision(0),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            limit,
            broken: false,
        }
    }

    /// Current journal revision.
    #[must_use]
    pub const fn revision(&self) -> WorldRevision {
        self.revision
    }

    /// Retention bound this journal was created with
    /// (`0` = unbounded).
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Whether an undo is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether a redo is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Number of transactions on the undo stack.
    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of transactions on the redo stack.
    #[must_use]
    pub fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }

    /// Whether the journal hit an uncompensable failure and now
    /// refuses all operations (see the crate docs). Broken is
    /// terminal: recreate the journal (typically by reloading the
    /// document) to continue editing.
    #[must_use]
    pub const fn is_broken(&self) -> bool {
        self.broken
    }

    /// Commit `txn` against `doc` under `permission`.
    ///
    /// Fails with no side effects when the journal is broken
    /// ([`CommandError::JournalBroken`]) or when
    /// `txn.base_revision` != the current revision
    /// ([`CommandError::StaleRevision`]). On a command failure the
    /// applied prefix is reverted: full compensation yields
    /// [`CommandError::ApplyFailed`] with journal and document as
    /// before; a failed compensation revert breaks the journal
    /// ([`CommandError::RollbackFailed`], document may be
    /// partially mutated). On success the revision bumps by one,
    /// the transaction joins the undo stack (oldest evicted past
    /// the limit), redo is cleared, and a receipt is returned.
    /// Empty transactions commit like any other (see crate docs).
    pub fn execute(
        &mut self,
        doc: &mut dyn Any,
        mut txn: Transaction,
        permission: Permission,
    ) -> Result<TransactionReceipt, CommandError> {
        if self.broken {
            return Err(CommandError::JournalBroken);
        }
        if txn.base_revision != self.revision {
            return Err(CommandError::StaleRevision {
                base: txn.base_revision.0,
                current: self.revision.0,
            });
        }
        let before = self.revision;
        let ctx = CommandContext {
            revision: txn.base_revision,
            permission,
        };
        for index in 0..txn.commands.len() {
            let result = txn.commands[index].apply(doc, &ctx);
            if let Err(message) = result {
                let command = txn.commands[index].name().to_owned();
                // Compensate the applied prefix, newest first. The
                // first failed revert stops compensation (earlier
                // commands are not attempted) and breaks the journal.
                for rollback_index in (0..index).rev() {
                    if txn.commands[rollback_index].revert(doc, &ctx).is_err() {
                        self.broken = true;
                        return Err(CommandError::RollbackFailed {
                            index: rollback_index,
                        });
                    }
                }
                return Err(CommandError::ApplyFailed {
                    index,
                    command,
                    message,
                });
            }
        }
        let after = WorldRevision(before.0.wrapping_add(1));
        self.revision = after;
        let receipt = TransactionReceipt {
            label: txn.label.clone(),
            revision_before: before,
            revision_after: after,
            applied: txn.len(),
            command_names: txn.names().iter().map(|name| (*name).to_owned()).collect(),
        };
        self.redo_stack.clear();
        self.undo_stack.push(txn);
        if self.limit != 0 {
            while self.undo_stack.len() > self.limit {
                // Oldest-first eviction; O(limit), documented.
                self.undo_stack.remove(0);
            }
        }
        Ok(receipt)
    }

    /// Undo the newest committed transaction against `doc`:
    /// revert its commands in reverse order under
    /// [`Permission::Write`], bump the revision, and move it to
    /// the redo stack. `Ok(None)` when there is nothing to undo.
    ///
    /// A failing revert breaks the journal
    /// ([`CommandError::RollbackFailed`]): the transaction is
    /// consumed (not restored to either stack), the document may
    /// be partially reverted, and every later operation returns
    /// [`CommandError::JournalBroken`].
    pub fn undo(&mut self, doc: &mut dyn Any) -> Result<Option<TransactionReceipt>, CommandError> {
        if self.broken {
            return Err(CommandError::JournalBroken);
        }
        let Some(mut txn) = self.undo_stack.pop() else {
            return Ok(None);
        };
        let before = self.revision;
        let ctx = CommandContext {
            revision: before,
            permission: Permission::Write,
        };
        for (index, command) in txn.commands.iter_mut().enumerate().rev() {
            if command.revert(doc, &ctx).is_err() {
                self.broken = true;
                return Err(CommandError::RollbackFailed { index });
            }
        }
        let after = WorldRevision(before.0.wrapping_add(1));
        self.revision = after;
        let receipt = TransactionReceipt {
            label: txn.label.clone(),
            revision_before: before,
            revision_after: after,
            applied: txn.len(),
            command_names: txn.names().iter().map(|name| (*name).to_owned()).collect(),
        };
        self.redo_stack.push(txn);
        Ok(Some(receipt))
    }

    /// Redo the newest undone transaction against `doc`: apply its
    /// commands forward under [`Permission::Write`], bump the
    /// revision, and move it back to the undo stack. `Ok(None)`
    /// when there is nothing to redo.
    ///
    /// Unlike `execute`, a failing apply here is **not**
    /// compensated: the journal breaks, the transaction is
    /// consumed, the document may be partially re-applied, and the
    /// error is [`CommandError::ApplyFailed`] plus the broken
    /// state (see `is_broken`). This asymmetry is deliberate v1:
    /// undo/redo replay commands that already applied/reverted
    /// cleanly once, so a failure signals a buggy or
    /// state-dependent command whose partial effects cannot be
    /// trusted either way.
    pub fn redo(&mut self, doc: &mut dyn Any) -> Result<Option<TransactionReceipt>, CommandError> {
        if self.broken {
            return Err(CommandError::JournalBroken);
        }
        let Some(mut txn) = self.redo_stack.pop() else {
            return Ok(None);
        };
        let before = self.revision;
        let ctx = CommandContext {
            revision: before,
            permission: Permission::Write,
        };
        for (index, command) in txn.commands.iter_mut().enumerate() {
            if let Err(message) = command.apply(doc, &ctx) {
                let command_name = command.name().to_owned();
                self.broken = true;
                return Err(CommandError::ApplyFailed {
                    index,
                    command: command_name,
                    message,
                });
            }
        }
        let after = WorldRevision(before.0.wrapping_add(1));
        self.revision = after;
        let receipt = TransactionReceipt {
            label: txn.label.clone(),
            revision_before: before,
            revision_after: after,
            applied: txn.len(),
            command_names: txn.names().iter().map(|name| (*name).to_owned()).collect(),
        };
        self.undo_stack.push(txn);
        Ok(Some(receipt))
    }
}

/// One registered command factory plus its registration id.
struct Registration {
    id: CommandId,
    factory: Arc<dyn Fn() -> Box<dyn DynCommand> + Send + Sync>,
}

/// Typed registry of command factories (spec §5: one registry for
/// editor tools, AI, scripts, CLI, and plugins). Registration is
/// by unique non-empty name; `create` stamps each new instance
/// with a sequential [`CommandEnvelope`]. See the crate docs for
/// the two wrapping id sequences.
pub struct CommandRegistry {
    next_registration_id: u32,
    // Interior mutability so `create(&self)` can stamp envelopes:
    // each call atomically claims the next id (`fetch_add` wraps at
    // `u32::MAX`, as documented). `Relaxed` suffices — the counter
    // itself is the synchronization, no other data is published.
    next_envelope_id: AtomicU32,
    registrations: HashMap<String, Registration>,
}

impl Default for CommandRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandRegistry {
    /// Empty registry; both id sequences start at `0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_registration_id: 0,
            next_envelope_id: AtomicU32::new(0),
            registrations: HashMap::new(),
        }
    }

    /// Register `factory` under `name`, returning its sequential
    /// registration id. Empty `name` => [`CommandError::InvalidName`];
    /// an already-registered `name` =>
    /// [`CommandError::DuplicateCommand`]. Failures consume no id.
    pub fn register(
        &mut self,
        name: &str,
        factory: impl Fn() -> Box<dyn DynCommand> + Send + Sync + 'static,
    ) -> Result<CommandId, CommandError> {
        if name.is_empty() {
            return Err(CommandError::InvalidName);
        }
        if self.registrations.contains_key(name) {
            return Err(CommandError::DuplicateCommand(name.to_owned()));
        }
        let id = CommandId(self.next_registration_id);
        self.next_registration_id = self.next_registration_id.wrapping_add(1);
        self.registrations.insert(
            name.to_owned(),
            Registration {
                id,
                factory: Arc::new(factory),
            },
        );
        Ok(id)
    }

    /// Create a fresh instance of the command registered as
    /// `name`, with an envelope stamped with the next sequential
    /// envelope id and `base_revision`. Unknown `name` =>
    /// [`CommandError::UnknownCommand`] (consumes no envelope id).
    pub fn create(
        &self,
        name: &str,
        base_revision: WorldRevision,
    ) -> Result<(CommandEnvelope, Box<dyn DynCommand>), CommandError> {
        let registration = self
            .registrations
            .get(name)
            .ok_or_else(|| CommandError::UnknownCommand(name.to_owned()))?;
        let command = (registration.factory)();
        let id = CommandId(self.next_envelope_id.fetch_add(1, Ordering::Relaxed));
        Ok((
            CommandEnvelope {
                id,
                name: name.to_owned(),
                base_revision,
            },
            command,
        ))
    }

    /// Registration id assigned to `name` by `register`, if any.
    /// This is the registration sequence, independent of envelope
    /// ids stamped by `create` (see crate docs).
    #[must_use]
    pub fn registration_id(&self, name: &str) -> Option<CommandId> {
        self.registrations.get(name).map(|reg| reg.id)
    }

    /// Whether `name` is registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.registrations.contains_key(name)
    }

    /// Number of registered command names.
    #[must_use]
    pub fn len(&self) -> usize {
        self.registrations.len()
    }

    /// Whether no commands are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.registrations.is_empty()
    }
}
