//! Toy-document tests for the `dabi_commands` journal + registry:
//! receipt/revision bookkeeping, execute atomicity via compensation,
//! the broken-journal policy, stale/permission gating, limit
//! eviction, and registry id sequences. The commands here are test
//! doubles only (no shipping command implementations exist yet).

use std::any::Any;

use dabi_commands::{
    CommandContext, CommandError, CommandJournal, CommandRegistry, DynCommand, Permission,
    Transaction, WorldRevision, doc_downcast, doc_mut,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CounterDoc {
    value: i32,
    items: Vec<String>,
}

struct AddCmd {
    n: i32,
}

impl DynCommand for AddCmd {
    fn name(&self) -> &'static str {
        "add"
    }

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        doc_mut::<CounterDoc>(doc)?.value += self.n;
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        doc_mut::<CounterDoc>(doc)?.value -= self.n;
        Ok(())
    }
}

struct PushCmd {
    text: String,
}

impl DynCommand for PushCmd {
    fn name(&self) -> &'static str {
        "push"
    }

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        doc_mut::<CounterDoc>(doc)?.items.push(self.text.clone());
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        doc_mut::<CounterDoc>(doc)?.items.pop();
        Ok(())
    }
}

struct FailCmd;

impl DynCommand for FailCmd {
    fn name(&self) -> &'static str {
        "fail"
    }

    fn apply(&mut self, _doc: &mut dyn Any, _ctx: &CommandContext) -> Result<(), String> {
        Err("boom".to_owned())
    }

    fn revert(&mut self, _doc: &mut dyn Any, _ctx: &CommandContext) -> Result<(), String> {
        Ok(())
    }
}

/// Applies cleanly but can never be reverted.
struct BadRevertCmd;

impl DynCommand for BadRevertCmd {
    fn name(&self) -> &'static str {
        "bad-revert"
    }

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        doc_mut::<CounterDoc>(doc)?.value += 1000;
        Ok(())
    }

    fn revert(&mut self, _doc: &mut dyn Any, _ctx: &CommandContext) -> Result<(), String> {
        Err("cannot revert".to_owned())
    }
}

/// Applies cleanly the first time, fails on every later apply
/// (i.e. on redo), to pin the redo-failure broken policy.
struct FailOnRedoCmd {
    attempts: u32,
}

impl DynCommand for FailOnRedoCmd {
    fn name(&self) -> &'static str {
        "fail-on-redo"
    }

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        self.attempts += 1;
        if self.attempts > 1 {
            return Err("second apply refused".to_owned());
        }
        doc_mut::<CounterDoc>(doc)?.value += 7;
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        doc_mut::<CounterDoc>(doc)?.value -= 7;
        Ok(())
    }
}

fn add_txn(label: &str, base: u64, n: i32) -> Transaction {
    Transaction::new(label, WorldRevision(base)).push(Box::new(AddCmd { n }))
}

#[test]
fn execute_undo_redo_revisions_and_receipts() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    assert_eq!(journal.revision(), WorldRevision(0));
    assert!(!journal.can_undo() && !journal.can_redo());

    let txn = Transaction::new("add-and-push", WorldRevision(0))
        .push(Box::new(AddCmd { n: 2 }))
        .push(Box::new(PushCmd {
            text: "a".to_owned(),
        }));
    assert_eq!(txn.len(), 2);
    assert!(!txn.is_empty());
    assert_eq!(txn.names(), ["add", "push"]);

    let receipt = journal
        .execute(&mut doc, txn, Permission::Write)
        .expect("execute commits");
    assert_eq!(receipt.label, "add-and-push");
    assert_eq!(receipt.revision_before, WorldRevision(0));
    assert_eq!(receipt.revision_after, WorldRevision(1));
    assert_eq!(receipt.applied, 2);
    assert_eq!(receipt.command_names, ["add", "push"]);
    assert_eq!(doc.value, 2);
    assert_eq!(doc.items, ["a"]);
    assert_eq!(journal.revision(), WorldRevision(1));
    assert!(journal.can_undo() && !journal.can_redo());
    assert_eq!(journal.undo_depth(), 1);

    let undone = journal
        .undo(&mut doc)
        .expect("undo succeeds")
        .expect("an entry exists");
    assert_eq!(undone.revision_before, WorldRevision(1));
    assert_eq!(undone.revision_after, WorldRevision(2));
    assert_eq!(undone.applied, 2);
    assert_eq!(undone.command_names, ["add", "push"]);
    assert_eq!(doc, CounterDoc::default());
    assert_eq!(journal.revision(), WorldRevision(2));
    assert!(!journal.can_undo() && journal.can_redo());
    assert_eq!(journal.redo_depth(), 1);

    let redone = journal
        .redo(&mut doc)
        .expect("redo succeeds")
        .expect("an entry exists");
    assert_eq!(redone.revision_before, WorldRevision(2));
    assert_eq!(redone.revision_after, WorldRevision(3));
    assert_eq!(doc.value, 2);
    assert_eq!(doc.items, ["a"]);
    assert_eq!(journal.revision(), WorldRevision(3));
    assert_eq!(journal.undo_depth(), 1);
    assert_eq!(journal.redo_depth(), 0);
}

#[test]
fn undo_and_redo_on_empty_journal_are_none() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    assert_eq!(journal.undo(&mut doc), Ok(None));
    assert_eq!(journal.redo(&mut doc), Ok(None));
    assert_eq!(journal.revision(), WorldRevision(0));
}

#[test]
fn failed_execute_compensates_and_leaves_journal_untouched() {
    let mut doc = CounterDoc {
        value: 10,
        items: vec!["keep".to_owned()],
    };
    let before = doc.clone();
    let mut journal = CommandJournal::new(10);

    let txn = Transaction::new("doomed", WorldRevision(0))
        .push(Box::new(AddCmd { n: 5 }))
        .push(Box::new(FailCmd))
        .push(Box::new(PushCmd {
            text: "never".to_owned(),
        }));
    let err = journal
        .execute(&mut doc, txn, Permission::Write)
        .expect_err("second command fails");
    assert_eq!(
        err,
        CommandError::ApplyFailed {
            index: 1,
            command: "fail".to_owned(),
            message: "boom".to_owned(),
        }
    );
    // Compensation reverted the Add; Push never ran.
    assert_eq!(doc, before);
    assert_eq!(journal.revision(), WorldRevision(0));
    assert_eq!(journal.undo_depth(), 0);
    assert_eq!(journal.redo_depth(), 0);
    assert!(!journal.is_broken());
}

#[test]
fn failed_compensation_breaks_journal_and_leaves_partial_doc() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);

    // Add(+1) -> BadRevert(+1000) -> Fail. Compensation tries
    // BadRevert first (reverse order) and fails; Add is never
    // reverted, so the doc keeps both effects: value == 1001.
    let txn = Transaction::new("uncompensable", WorldRevision(0))
        .push(Box::new(AddCmd { n: 1 }))
        .push(Box::new(BadRevertCmd))
        .push(Box::new(FailCmd));
    let err = journal
        .execute(&mut doc, txn, Permission::Write)
        .expect_err("compensation fails");
    assert_eq!(err, CommandError::RollbackFailed { index: 1 });
    assert_eq!(doc.value, 1001);
    assert!(journal.is_broken());
    assert_eq!(journal.revision(), WorldRevision(0));
    assert_eq!(journal.undo_depth(), 0);

    // Broken is terminal for every operation, even with a
    // revision-correct transaction.
    let retry = add_txn("retry", 0, 1);
    assert_eq!(
        journal.execute(&mut doc, retry, Permission::Write),
        Err(CommandError::JournalBroken)
    );
    assert_eq!(journal.undo(&mut doc), Err(CommandError::JournalBroken));
    assert_eq!(journal.redo(&mut doc), Err(CommandError::JournalBroken));
    assert_eq!(doc.value, 1001);
}

#[test]
fn failed_undo_consumes_entry_and_breaks_journal() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    let txn = Transaction::new("bad", WorldRevision(0)).push(Box::new(BadRevertCmd));
    journal
        .execute(&mut doc, txn, Permission::Write)
        .expect("apply alone succeeds");
    assert_eq!(doc.value, 1000);
    assert_eq!(journal.undo_depth(), 1);

    let err = journal.undo(&mut doc).expect_err("revert fails");
    assert_eq!(err, CommandError::RollbackFailed { index: 0 });
    assert!(journal.is_broken());
    // Entry consumed, not restored: undo is empty, redo is empty
    // but refuses, and the doc keeps the applied effect.
    assert_eq!(journal.undo_depth(), 0);
    assert_eq!(journal.redo_depth(), 0);
    assert!(!journal.can_undo() && !journal.can_redo());
    assert_eq!(doc.value, 1000);
    assert_eq!(journal.revision(), WorldRevision(1));
    assert_eq!(journal.redo(&mut doc), Err(CommandError::JournalBroken));
}

#[test]
fn failed_redo_breaks_journal_and_consumes_entry() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    let txn =
        Transaction::new("flaky", WorldRevision(0)).push(Box::new(FailOnRedoCmd { attempts: 0 }));
    journal
        .execute(&mut doc, txn, Permission::Write)
        .expect("first apply succeeds");
    journal.undo(&mut doc).expect("undo succeeds");
    assert_eq!(doc.value, 0);
    assert_eq!(journal.redo_depth(), 1);

    let err = journal.redo(&mut doc).expect_err("second apply fails");
    assert_eq!(
        err,
        CommandError::ApplyFailed {
            index: 0,
            command: "fail-on-redo".to_owned(),
            message: "second apply refused".to_owned(),
        }
    );
    assert!(journal.is_broken());
    assert_eq!(journal.redo_depth(), 0);
    assert_eq!(journal.undo_depth(), 0);
    // The failing apply refused before mutating.
    assert_eq!(doc.value, 0);
    assert_eq!(journal.undo(&mut doc), Err(CommandError::JournalBroken));
}

#[test]
fn stale_base_revision_applies_nothing() {
    let mut doc = CounterDoc {
        value: 3,
        items: vec![],
    };
    let mut journal = CommandJournal::new(10);
    let err = journal
        .execute(&mut doc, add_txn("stale", 5, 1), Permission::Write)
        .expect_err("base 5 != current 0");
    assert_eq!(
        err,
        CommandError::StaleRevision {
            base: 5,
            current: 0
        }
    );
    assert_eq!(doc.value, 3);
    assert_eq!(journal.revision(), WorldRevision(0));
    assert_eq!(journal.undo_depth(), 0);
    assert!(!journal.is_broken());
}

#[test]
fn read_only_execute_fails_with_permission_message() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    let err = journal
        .execute(&mut doc, add_txn("readonly", 0, 4), Permission::ReadOnly)
        .expect_err("AddCmd calls ensure_write first");
    assert_eq!(
        err,
        CommandError::ApplyFailed {
            index: 0,
            command: "add".to_owned(),
            message: "permission denied: write access required".to_owned(),
        }
    );
    assert_eq!(doc, CounterDoc::default());
    assert_eq!(journal.revision(), WorldRevision(0));
    assert!(!journal.is_broken());
}

#[test]
fn limit_evicts_oldest_undo_entries() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(2);
    assert_eq!(journal.limit(), 2);
    for base in 0..3 {
        journal
            .execute(&mut doc, add_txn("step", base, 1), Permission::Write)
            .expect("each step commits at its base revision");
    }
    assert_eq!(doc.value, 3);
    assert_eq!(journal.undo_depth(), 2);
    journal.undo(&mut doc).expect("undo newest");
    journal.undo(&mut doc).expect("undo second");
    // The first transaction was evicted: its +1 is permanent and a
    // third undo finds nothing.
    assert_eq!(doc.value, 1);
    assert_eq!(journal.undo(&mut doc), Ok(None));
    assert_eq!(journal.revision(), WorldRevision(5));
}

#[test]
fn limit_zero_is_unbounded() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(0);
    assert_eq!(journal.limit(), 0);
    for base in 0..3 {
        journal
            .execute(&mut doc, add_txn("step", base, 1), Permission::Write)
            .expect("each step commits at its base revision");
    }
    assert_eq!(journal.undo_depth(), 3);
}

#[test]
fn empty_transaction_still_commits() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    let txn = Transaction::new("empty", WorldRevision(0));
    assert!(txn.is_empty());
    assert_eq!(txn.len(), 0);

    let receipt = journal
        .execute(&mut doc, txn, Permission::Write)
        .expect("empty txn commits (documented)");
    assert_eq!(receipt.applied, 0);
    assert_eq!(receipt.command_names, Vec::<String>::new());
    assert_eq!(receipt.revision_before, WorldRevision(0));
    assert_eq!(receipt.revision_after, WorldRevision(1));
    assert_eq!(journal.undo_depth(), 1);

    let undone = journal.undo(&mut doc).expect("undo empty commits");
    assert_eq!(undone.expect("entry exists").applied, 0);
    assert_eq!(journal.revision(), WorldRevision(2));
    let redone = journal.redo(&mut doc).expect("redo empty commits");
    assert_eq!(redone.expect("entry exists").applied, 0);
    assert_eq!(journal.revision(), WorldRevision(3));
}

#[test]
fn execute_clears_redo_stack() {
    let mut doc = CounterDoc::default();
    let mut journal = CommandJournal::new(10);
    journal
        .execute(&mut doc, add_txn("one", 0, 1), Permission::Write)
        .expect("commits");
    journal.undo(&mut doc).expect("undo ok");
    assert_eq!(journal.redo_depth(), 1);
    journal
        .execute(&mut doc, add_txn("two", 2, 10), Permission::Write)
        .expect("new branch commits at current revision");
    assert_eq!(journal.redo_depth(), 0);
    assert!(!journal.can_redo());
    assert_eq!(doc.value, 10);
}

#[test]
fn wrong_document_type_surfaces_as_apply_failed() {
    let mut journal = CommandJournal::new(10);
    let mut not_a_counter = String::from("nope");
    let err = journal
        .execute(
            &mut not_a_counter,
            add_txn("wrong-doc", 0, 1),
            Permission::Write,
        )
        .expect_err("AddCmd needs a CounterDoc");
    match err {
        CommandError::ApplyFailed {
            index: 0,
            command,
            message,
        } => {
            assert_eq!(command, "add");
            assert!(
                message.starts_with("wrong document type"),
                "message was: {message}"
            );
        }
        other => panic!("expected ApplyFailed, got {other:?}"),
    }
    assert_eq!(not_a_counter, "nope");
    assert!(!journal.is_broken());
}

#[test]
fn typed_and_string_downcast_helpers() {
    let mut doc = CounterDoc::default();
    let any_doc: &mut dyn Any = &mut doc;
    assert!(doc_mut::<CounterDoc>(any_doc).is_ok());

    let mut text = String::from("x");
    let any_text: &mut dyn Any = &mut text;
    assert_eq!(
        doc_downcast::<CounterDoc>(any_text),
        Err(CommandError::WrongDocumentType)
    );
    let msg = doc_mut::<CounterDoc>(any_text).expect_err("wrong type");
    assert!(msg.starts_with("wrong document type"), "msg: {msg}");
}

#[test]
fn registry_assigns_sequential_ids_and_stamps_envelopes() {
    let mut registry = CommandRegistry::new();
    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);

    let add_id = registry
        .register("add", || -> Box<dyn DynCommand> {
            Box::new(AddCmd { n: 1 })
        })
        .expect("register add");
    let push_id = registry
        .register("push", || -> Box<dyn DynCommand> {
            Box::new(PushCmd {
                text: "x".to_owned(),
            })
        })
        .expect("register push");
    assert_eq!(add_id, dabi_commands::CommandId(0));
    assert_eq!(push_id, dabi_commands::CommandId(1));
    assert_eq!(registry.registration_id("add"), Some(add_id));
    assert_eq!(registry.registration_id("push"), Some(push_id));
    assert_eq!(registry.registration_id("missing"), None);
    assert!(registry.contains("add"));
    assert!(!registry.contains("missing"));
    assert_eq!(registry.len(), 2);
    assert!(!registry.is_empty());

    // Envelope ids are their own sequence, also starting at 0.
    let (first_env, mut first_cmd) = registry
        .create("add", WorldRevision(7))
        .expect("create add");
    assert_eq!(first_env.id, dabi_commands::CommandId(0));
    assert_eq!(first_env.name, "add");
    assert_eq!(first_env.base_revision, WorldRevision(7));
    assert_eq!(first_cmd.name(), "add");

    let (second_env, second_cmd) = registry
        .create("push", WorldRevision(9))
        .expect("create push");
    assert_eq!(second_env.id, dabi_commands::CommandId(1));
    assert_eq!(second_env.base_revision, WorldRevision(9));
    assert_eq!(second_cmd.name(), "push");

    // Created instances are live commands against a real doc.
    let mut doc = CounterDoc::default();
    let ctx = CommandContext {
        revision: WorldRevision(7),
        permission: Permission::Write,
    };
    first_cmd
        .apply(&mut doc, &ctx)
        .expect("created cmd applies");
    assert_eq!(doc.value, 1);
}

#[test]
fn registry_rejects_duplicates_unknown_and_empty() {
    let mut registry = CommandRegistry::new();
    registry
        .register("add", || -> Box<dyn DynCommand> {
            Box::new(AddCmd { n: 1 })
        })
        .expect("register add");

    assert_eq!(
        registry.register("add", || -> Box<dyn DynCommand> {
            Box::new(AddCmd { n: 2 })
        }),
        Err(CommandError::DuplicateCommand("add".to_owned()))
    );
    assert_eq!(
        registry.register("", || -> Box<dyn DynCommand> { Box::new(AddCmd { n: 3 }) }),
        Err(CommandError::InvalidName)
    );

    // Failed registrations consumed no registration id: the next
    // successful one is 1, not 3.
    let fail_id = registry
        .register("fail", || -> Box<dyn DynCommand> { Box::new(FailCmd) })
        .expect("register fail");
    assert_eq!(fail_id, dabi_commands::CommandId(1));

    assert_eq!(
        registry
            .create("missing", WorldRevision(0))
            .map(|(env, _)| env),
        Err(CommandError::UnknownCommand("missing".to_owned()))
    );
    // The failed create consumed no envelope id either.
    let (env, _) = registry
        .create("fail", WorldRevision(0))
        .expect("create fail");
    assert_eq!(env.id, dabi_commands::CommandId(0));
    assert_eq!(registry.len(), 2);
}
