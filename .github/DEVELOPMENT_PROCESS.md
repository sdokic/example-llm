# Development process

Every change starts from a numbered user case. The same number ties together the case, its implementation plan, its notes and its code.

## Files
All process files live in `.github/user-cases/`. `NNN` is a zero-padded number shared by the set.

| Step | File | Purpose |
|---|---|---|
| 1 | `case-NNN.md` | What the user wants and how we know it is done |
| 2 | `implementation-NNN.md` | How we will build it |
| 3 | `note-NNN.md` | Decisions, findings and problems found along the way |
| 4 | code + tests | The change itself |

Example: `case-001.md`, `implementation-001.md`, `note-001.md`.

## Steps
1. **Create the branch.** When starting work on a new case, create a branch named after the case number, for example `001` for `case-001`. Branch from `main` (up to date). All work for the case, including the case, plan and notes files, ends up committed on this branch, but only when the user asks for the commit. Until then the files stay uncommitted so the user can review them.
2. **Create the user case.** Write `case-NNN.md` using the template below. Use the next free number. Do not start the implementation until the case has acceptance criteria.
3. **Create the implementation plan.** Write `implementation-NNN.md`: affected projects and files, the approach, tests to add, and the order of work. Keep it short. Check it against CLAUDE.md (architecture rules, open decisions) and any matching skill in `.claude/skills/`.
4. **Create the notes file.** Start `note-NNN.md` and add to it as you work: decisions and why, surprises, things deferred, follow-up cases. Date each entry.
5. **Implement and test.** Build what the plan says, add tests for each acceptance criterion, run the tests (`dotnet test`, and `npm test` in `src/client/tiny/` when the change touches the UI). Tick off the acceptance criteria in the case file.
6. **Create the pull request and tick Done.** Add the case to `user-cases.md` when you create it (one row, Done unchecked). When the pull request is created, tick its **Done** checkbox (`[x]`) in `user-cases.md`, in the same branch, before the PR is opened or as a follow-up commit on it.

A case is done when every acceptance criterion is ticked, the tests pass, and the notes record anything the next person needs to know.

## Rules
- One case, one branch. The branch name is the zero-padded case number (`001`, `002`, ...). Never work on a case directly on `main`.
- One case per change. If scope grows, open a new case and link it in the notes.
- If the plan changes during implementation, update `implementation-NNN.md` and add a line to the notes explaining why.
- Reference the case number in commit messages, for example `case-001: add tokenizer`.
- When a case settles an open decision in CLAUDE.md, update CLAUDE.md in the same change.

## Templates

### case-NNN.md
```markdown
# Case NNN: <short title>

Status: draft | planned | in progress | done

## User story
As a <who>, I want <what>, so that <why>.

## Acceptance criteria
- [ ] <observable, testable statement>
- [ ] <observable, testable statement>

## Out of scope
- <what this case does not cover>
```

### implementation-NNN.md
```markdown
# Implementation NNN: <short title>

Case: case-NNN.md

## Approach
<how it will work, in a few sentences>

## Changes
- <project/file>: <what changes>

## Tests
- <test> covers <acceptance criterion>

## Order of work
1. <step>
2. <step>
```

### note-NNN.md
```markdown
# Notes NNN: <short title>

## Decisions
- YYYY-MM-DD: <decision and reason>

## Findings and problems
- YYYY-MM-DD: <what was found, what was done>

## Follow-ups
- <deferred work, link to new case if opened>
```
