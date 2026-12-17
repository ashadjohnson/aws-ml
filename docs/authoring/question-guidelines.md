# Writing practice questions

Questions live in `assessments/question-bank/domain-*.yaml` under a top-level `questions:` list. The loader
validates every question at start-up and the tests fail on any invalid one.

```yaml
- id: D3-017                     # unique; domain prefix + number
  domain: D3
  task: '3.1'                    # exam task statement
  objective: Choose an inference option from latency and traffic
  topic: inference-options       # used for weak-area analysis
  services: [Amazon SageMaker AI]
  difficulty: medium             # easy | medium | hard
  type: scenario                 # multiple-choice | multiple-response | ordering | scenario | architecture | troubleshooting
  lessons: [D3-L02]
  question: |
    A retailer scores 20,000 requests a month ...
  options:
    A: ...
    B: ...
    C: ...
    D: ...
  answer: B                      # a list for multiple-response and ordering
  explanation: |
    Why B is right, with the deciding fact.
  why_wrong:                     # required for every wrong option (not for ordering)
    A: ...
    C: ...
    D: ...
  concept: One sentence the learner should remember.
  references: [https://docs.aws.amazon.com/...]
```

## Rules

- **Exam style.** A realistic scenario, one best answer (or exactly the stated number for multiple response), and
  plausible distractors that test a real misconception. Avoid "all of the above" and trick wording.
- **Multiple response** needs at least five options and at least two answers. **Ordering** answers list every option
  exactly once, in order.
- **Spread answers.** Do not let the correct letter cluster on A; the bank's tests check the distribution.
- **Unofficial.** Never copy real exam questions or third-party question banks. Every question is original.
- **Current facts.** Use current service names (for example SageMaker AI, Data Firehose) and verify limits in AWS
  documentation; put the page in `references`.
- Each lesson needs at least three questions; each task statement should have easy, medium and hard questions.

Run `uv run pytest tests/test_question_bank.py` after editing.
