# LLM usage summary

Tool: Claude Code (Anthropic), model Claude Opus 5.5, terminal session in this repository, 26 November – 7 December 2026.
The report's "LLM Usage Disclosure" section (section 8) describes the use; this file lists where it was used.

| Area | What the tool did | Example prompt |
|---|---|---|
| Planning | Read the exam document and listed the tasks; proposed options with trade-offs for each question | "Plan Q4 with options and trade-offs before writing code" |
| Code | Wrote and improved the scripts in `src/` and `scripts/` and the notebooks, following my design choices | "Implement the Q3 regression experiments" |
| Learning | Explained the libraries and methods used (scikit-learn pipelines, boosting, CV schemes) | "Why is the depth-3 AdaBoost curve noisy?" |
| Debugging and checks | Found and fixed bugs (e.g. a diverging HistGradientBoosting model), ran small test runs, wrote `checks` commands that compare the numbers in the text with the outputs | "Check every number in section 5 against the outputs" |
| Research | Searched for datasets, documentation and related papers | "Find labelled cybersecurity datasets that fit the exam constraints" |
| Report | Drafted parts of the text and corrected grammar and language; layout of tables and figures | "Fix the grammar of this paragraph" |
| Review | Independent review runs (exam requirements, fact check, code, language, layout) | "Review the report against the exam document and list missing items" |

My decisions: datasets, models and parameter ranges, selection weights, and when to run the single TEST evaluation.
All numeric results in the report come from running the code in this repository.
