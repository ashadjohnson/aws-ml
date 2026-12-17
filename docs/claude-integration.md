# Optional Claude integration

Nothing in the course requires Claude or an API key. These features add value when the Claude Code CLI (`claude`)
is installed; without it, each command saves its prompt as Markdown in `<data dir>/claude-prompts/` so you can paste
it into any assistant.

## Commands

| Command | What it sends |
|---|---|
| `aws-ml-course claude explain D2-L05 [--section 6] [--level beginner\|intermediate\|advanced] [--question "..."]` | The lesson (or one section), its objectives and task statements, and your question, with instructions to explain at that depth |
| `aws-ml-course claude review D3-L01-LAB` | The lab's objectives and validation checks, your source files (size-capped), and the latest validation output, asking for a review against the objectives, security and cost |
| `aws-ml-course claude questions D1 --count 5` (scope: domain, task such as 2.3, lesson ID or topic) | The course question schema and examples, asking for new unofficial questions. Results are validated with the same rules as the bank before being saved to `assessments/question-bank/generated/` |

Every command accepts `--print-only` to write the prompt without calling Claude.

Generated questions are marked `source: generated-unofficial`, are loaded with the bank, and can be excluded by deleting the
`generated/` folder. Review them before relying on them: they are unofficial and can be wrong.

## Working on the course with Claude Code

`CLAUDE.md` describes the repository, its rules (safety, labelling, the 16-section lesson format) and how to test.
`.claude/commands/` provides three slash commands:

- `/explain-lesson <ID>`: explain a lesson the way the course would, with exam traps
- `/review-lab <ID>`: run a lab's validation and review the implementation
- `/generate-questions <scope> <count>`: write new questions in the bank format and validate them

## Privacy

Prompts contain course content and, for `review`, the files in your lab directory. They never include AWS
credentials or your progress database. Check what you send if your lab directory contains anything private.
